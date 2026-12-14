# Movement critic／reward 的固定條件診斷

2026-12-09 後續修復：目前正式重跑目錄為
`../results/movement_diagnosis/formal_20261209_v6`，沿用原 v4 的場景、模型與評分參數，
重新計算全部結果。CPU 啟動的窄幅修正及 Windows 原生證據見
[movement_cpu_startup_fix_audit.md](movement_cpu_startup_fix_audit.md)。
六個修復後真實案例均已到原本第 500 秒；重複、記錄、snapshot 與切分還原的
完整驗證見 `../results/movement_crash_repro/20261209/repair_verification.json`。
v6 已於臺灣時間 2026-12-09 15:41 完成：180 policy、12 snapshot source、
48 snapshots、240 candidate 與 20 smoothing jobs，完整 coverage 為
`COMPLETE_VERIFIED_DESIGN`。來源 checkpoint 雜湊、無訓練更新、reward 核帳與
48 個 actor snapshot 重播均通過。115 項受影響測試通過。
正式判讀見 [繁體中文結論](../../results/movement_diagnosis/formal_20261209_v6/diagnosis_conclusion_zh_TW.md)
與 [完整統計報告](../../results/movement_diagnosis/formal_20261209_v6/report_zh_TW.md)。
以下 v4 失敗紀錄保留作歷史證據，不代表 v6 也發生相同故障。

這個入口用現有 A/D checkpoints，比較「完整一集的 actor 與暖機隨機移動」，
以及「同一狀態只換第一步動作，後續固定 actor」的結果。目的是區分 critic
排序問題、reward 與 Complete EE 的取捨，或證據仍不足。

它只執行 evaluation：不重新訓練、不改 reward、不寫入來源 run/checkpoint。
網路設為 eval，routing 學習與探索關閉，optimizer、replay、訓練更新計數與
dual 均須通過凍結檢查；來源 checkpoint 檔案執行前後也核對 SHA256。
入口固定使用 CPU，避免佔用現正訓練的 GPU。

Reward、action、參數時點與終端的詳細定義見
[movement_diagnosis_contract.md](movement_diagnosis_contract.md)。

## 本輪矩陣與固定條件

歷史 v4 目錄為 `../results/movement_diagnosis/formal_20261209_v4`，
當時沿用 v3 固定 plan，僅 1 個 policy、2 個 snapshot sources 完成，主要
candidates 與 sensitivity 都是 0；這些不完整資料沒有用於 v6 的正式統計。
CPU 診斷啟動仍查詢 CUDA runtime、觸發 driver 背景 execute AV 的證據與窄幅
修正現已完成。v6 保留原場景／模型／horizon，重新計算全部正式資料。
Prepare 時共同最新 checkpoint 是 ep200；要求的 ep50/100/200 再加共同最新
ep200 後去重，因此是以下六個 actor 模型，不是額外重複測一次 ep200：

| 組別 | Encoding | Critic／actor 啟動步數 | Policy comparison checkpoints |
| --- | --- | --- | --- |
| A | raw heading | 10000／10000 | 50、100、200 |
| D | sin/cos | 2000／10000 | 50、100、200 |

每集維持 500 秒、20 秒 periodic task reassignment，以及原 Search/Hover、
任務分配、封包與物理移動規則。來源 run 使用程式預設的既有 A/D 路徑，完整
來源及模型 hash 保存在 `diagnosis_metadata.json`。新目錄 prepare 會重新盤點
實際存在的 checkpoints；若日後共同最新已增加，以新 plan 為準，不能稱為
精確重現本輪六模型矩陣。缺少的 requested checkpoints 會明確列出。

固定 validation manifest 為 20 個場景，manifest seed 20260817；RoI 2–7 各
3 個場景、RoI 8 有 2 個場景。所有模型及隨機動作 seeds 都使用同一 manifest。

### 測試一：完整 actor 與完整隨機移動

- 6 個 actor × 20 scenes，actor 不加探索噪聲。
- 原暖機的 48 維 uniform[-1,1] 隨機 command，每 scene 用 3 個獨立 action
  seeds：2026081701、2026081702、2026081703；不是改成 Cartesian uniform。
- Random 共同基準只需 3 × 20 次；合計 180 個 policy comparison jobs。
- 全部使用 A ep200 的同一個 routing checkpoint，並使用其 after-episode
  lambda、movement mu、routing lambda-cost、scale 與 effective weights。
  這些值在所有 rollouts 中凍結，不對不同 actor 換另一把評分尺。
- Action RNG 與環境／channel RNG 分開；Search/Hover 的既有控制仍保留。

本輪共同參考為 lambda=0.00012640863909264022、mu=1.1808802884470488、
routing lambda-cost=1.1808802884470488、delay scale=10，effective geometry
weights 為 C9=1、C10=0、COM=1。兩個 dual 在本輪相同是檔案中核對到的事實，
程式不把 routing lambda 當作 movement mu 的通用替代來源。

### 測試二：同 snapshot 的動作排序

優先用 A/D 共同 ep200。每個模型取預先指定的 validation scenes
`[0,1,2,3,4,6]`，每個 scene 在 50、150、300、450 秒的 decision boundary
取樣，目標為每模型 24 個 snapshots，共 48 個。

若預定時間沒有 policy-owned UAV，取第一個後續有可控 UAV 的 decision，
保存 requested 與 actual time；未捕捉到的時間另列，不能默認為已取得全部
24 個。選樣不依 EE、reward 或 Q 值挑有利樣本。

每個 snapshot 比較 deterministic actor 與 4 個依原暖機分布抽出的 joint
actions，candidate seed=2026081704。所有候選使用相同 mask、Search 覆寫及
物理投影；只執行不同的第一個 movement command，後續使用該 checkpoint 的
deterministic online actor，routing 使用該模型配套的固定 routing checkpoint。
預期為 48 × 5 = 240 個主要 candidate rollouts。

這一測試以各模型最後一集 learner 使用的 lambda/mu/lambda-cost 計分，
不是測試一的共同 after 參考。Mu 從 committed training CSV 逐集復算，且
after 值必須符合 checkpoint metadata；lambda-used、lambda-cost-used 取
該集 CSV 欄位。Output 記錄來源與參數時點，不能跨兩個測試直接混比 reward。

Actor 更新最大化 Q1，所以主要排序、pairwise reversal 與 regret 都以 Q1
為主；Q2 與 min(Q1,Q2) 也保留。兩候選須從同一 snapshot 開始且具有相同
後續 policy，不能把 Q(actor action) 直接拿來對照整集 random policy 的 return。

### Target smoothing 敏感度

主測試 suffix 是 deterministic online actor，與訓練時 lagged target actor
加 smoothing 的分布不同。額外對 A/D 各一個預定 450 秒的晚期 snapshot，
用 smoothing seeds 2026081705、2026081706，各重跑 5 個 first-action candidates；
若該指定 snapshot 可用，合計 20 次短尾段敏感度測試。

後續 command 由 frozen target actor 加原有 clipped Gaussian noise 產生，
再走共用 projection：speed/vertical clamp、heading 週期 wrap，並保留角色
mask。沒有先把 heading clamp 成不等價的邊界動作。小規模敏感度結果只能
協助判斷主測試對 continuation policy 的依賴，不能當作精確 Q 真值的證明。

## Snapshot 還原範圍與驗證

Snapshot 是 movement decision 前的完整 runtime graph，不只是位置陣列。
`movement_diagnosis_runtime.py` 明列需要還原的 function-local state；
`movement_diagnosis_snapshot.py` 保留共享物件 alias 與 cycles，並核對語意
checksum。包含：

- UAV／SR 位置、角色、任務、RoI discovery／route／Search manager 狀態，
  環境時間、通訊幾何與已抽樣 channel 狀態及 caches。
- SR／UAV queues、每個 packet 與 deadline、部分傳輸量與接收端 lock、
  generation clocks、eligible／first-violation 記帳、pending routing decisions
  與 transition ledger。保留 queue 與 packet 之間的原始共享引用。
- Named RNG streams 與其共享引用，另保存 Python、NumPy、Torch CPU 的
  global RNG states；動作 seeds 與 smoothing seeds 是獨立診斷控制流。
- 已累積的 B、E、reward、QoS、geometry、routing counters、診斷 statistics、
  trajectory prefix、current observation／mask 與 expected-next observation。

網路、optimizer、replay 與 callbacks 不放入 snapshot；它們由該 job 指定的
固定 checkpoints／控制器提供，不能透過 snapshot 悄悄換模型或更新訓練。
Snapshot 以 streaming、lossless gzip level 1 保存成 `.pkl.gz`，還原時同時
檢查 gzip 完整性及原 semantic checksum；壓縮不刪減 queue、packet 或 RNG。
相同 snapshot 的 actor first action 後接相同 actor suffix，必須與原 source
rollout 的 suffix trajectory／reward 完全重現；所有候選記錄該驗證結果。

完整正式 rollout 到原 500 秒終端，movement gamma=1，最後一步不 bootstrap。
Empirical return 是 suffix 完整 reward sum；保留線上 double 與以 frozen
parameters 重建的 float32 replay reward return，不用待檢驗 critic 的尾估值
充當真值。縮短 smoke horizon 的結果不具有原 500 秒 Q 真值的意義。

## 可重複命令

以下在 `UAV_HRL` 目錄執行。文件不會自行啟動任何工作。

### 先做少量 smoke

```powershell
$python = '..\envs\uav_hrl\python.exe'
& $python -X utf8 .\run_movement_diagnosis.py `
    --smoke --workers 2 --torch-threads 1 `
    --output-dir '..\results\movement_diagnosis\smoke_reproduction'
```

Smoke 使用 2 scenes、12 秒 horizon 與 3／8 秒 snapshots，檢查核帳、投影、
snapshot 重播及無訓練更新；不能據此判定哪個 trained policy 較好。

### 互動式 PowerShell 接續：單 worker、不使用 chunk restore

以下是交接後可嘗試的直接入口，**尚未證明能避開 native fault**。先確認之前的
dispatcher／shard 都已退出，才從 `UAV_HRL` 在同一個 PowerShell 執行：

```powershell
$python = '..\envs\uav_hrl\python.exe'
$diag = '..\results\movement_diagnosis\formal_20261209_v4'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:PYTHONFAULTHANDLER = '1'
& $python -X utf8 -X faulthandler .\run_movement_diagnosis.py `
    --output-dir $diag --phase all --workers 1 --torch-threads 1
if ($LASTEXITCODE -ne 0) { throw 'Diagnosis failed; preserve native stderr and the partial outputs.' }
& $python -X utf8 .\diagnostics\complete_movement_diagnosis_report.py $diag
```

既有 plan 的 source 與 checkpoint hashes 在交接時仍相符，因此改用這個
execution backend **不需要新 output**。每個已完成 `result.json` 的 configuration
fingerprint 相符才使用 cache；policy 先跑完，再跑 sources／candidates／sensitivity，
最後核帳與分析。`--workers 1` 直接呼叫 `run_job`，不建立 process pool。

這裡的「接續」只重用完整 jobs。沒有 `result.json` 的 policy／source 從原始
第 0 秒重跑，忽略 `chunk_resume.pkl.gz/json`；它們不會延續目前 chunk interval。
Candidates 仍按原診斷設計載入自己的 source snapshot，並保存四個指定時間的
source snapshots，沒有取消 snapshot 或 diagnostic hooks。舊的 chunk files
可能仍留在目錄，但普通 runner 不讀它們；不要靠刪除／重置 native retry budget
反覆啟動已用盡預算的 chunk dispatcher。

如果 frozen simulation sources 或 chunk helper 已改動，原 v4 會拒絕重用；
此時才建立新目錄，保留原場景／checkpoint／評分參考：

```powershell
$freshDiag = '..\results\movement_diagnosis\formal_interactive_reproduction'
& $python -X utf8 .\run_movement_diagnosis.py --output-dir $freshDiag `
    --phase prepare --workers 1 --plan-from $diag
if ($LASTEXITCODE -ne 0) { throw 'Preparing the new frozen plan failed.' }
& $python -X utf8 -X faulthandler .\run_movement_diagnosis.py --output-dir $freshDiag `
    --phase all --workers 1 --torch-threads 1
if ($LASTEXITCODE -ne 0) { throw 'Diagnosis failed; preserve native stderr and the partial outputs.' }
& $python -X utf8 .\diagnostics\complete_movement_diagnosis_report.py $freshDiag
```

新 output 會重建 job paths 與 fingerprints，所以不會自動承接 v4 的完成 cache。
不要複製舊 `result.json` 或手改其 fingerprint。上述兩個入口的 `--help` 語法
與 cache／start-interval 路徑已核查；沒有把這些交接命令再啟動為新的長工作。

### 已嘗試的 chunk backend：固定 plan 與背景 dispatcher

新目錄可從既有 plan 固定相同 checkpoints／場景。以下 `prepare` 範例使用
新的 reproduction 目錄；不應對正在執行的 v4 再啟動第二個 dispatcher。

```powershell
$python = '..\envs\uav_hrl\python.exe'
$diag = '..\results\movement_diagnosis\formal_chunk_reproduction'
& $python -X utf8 .\run_movement_diagnosis.py `
    --output-dir $diag --phase prepare --workers 16 --torch-threads 1 `
    --plan-from '..\results\movement_diagnosis\formal_20261209_v4'
```

若要重新選取新場景，而不是重現本輪 plan，可移除 `--plan-from`，明示原本
20 scenes、500 秒、seed 20260817、checkpoints 50/100/200、三個 random seeds、
六個 snapshot scenes、四個 snapshot times 與兩個 smoothing seeds；不要把
重新選取後的模型／場景稱為原固定矩陣的精確重現。

正式 v4 曾使用以下參數；該批次已失敗，命令保留供重現其執行方式，不代表
已修復或應無限重啟。執行前須確認前一程序退出，且任何失敗 transaction
已核對；有效已完成 jobs 會跳過，native retry budget 不會因重啟而重置。

```powershell
$diag = '..\results\movement_diagnosis\formal_20261209_v4'
$golden = '..\results\movement_diagnosis\formal_20261209_v2\direct_cpu_probe\result.json'
& $python -X utf8 .\diagnostics\execute_chunked_movement_diagnosis.py $diag `
    --workers 16 --chunk-size 200 --max-chunk-wall-seconds 50 --child-timeout-seconds 110 `
    --golden-result $golden `
    --native-access-violation-retries 2
```

Parent 只用標準庫與 threads，不載入 Torch／simulator。每個 case 同時只有
一個 owner；每次以新的 CPU child process 執行一個 chunk。預設 child timeout
45 秒、wall budget 5 秒；本輪接續命令明示 timeout 110 秒、wall budget 50 秒、
至多 200 新 movement steps，以攤平每次載入／checksum 所需約 8–11 秒開銷。
Timeout 必須有限且大於 wall budget。Wall budget
在 movement pre-action boundary 檢查，包含完整保存 snapshot 的實際 process
耗時可以較長。這不是縮短 episode，也不插入 done 或 bootstrap transition。
`CHUNK_PAUSED` 只表示保存後續狀態；真正 500 秒 terminal 的 `COMPLETED` 才算
一個完整 job。所有原 queues、packet identities、alias、RNG、統計與 prefix
保留後，由下一個 process 接續。

預設順序是 policy case 0 單跑與 optional golden measurements gate，接著
sources → build-candidates → 其餘 policy → candidates → sensitivity → finalize
→ report supplement。數量從 plan 讀取；本輪預期 12 sources、180 policies、
240 candidates、20 sensitivity。Main `finalize` 負責原本的外生 RNG 配對、
snapshot actor replay、reward／frozen-state／checkpoint 核帳，通過後才記
正式 `COMPLETED`。只跑 `--phases sources` 等部分階段時，整體記為
`PARTIAL_PHASE_COMPLETE`，不當作正式完成。

若互動工具有執行時間上限，可在 PowerShell 使用隱藏背景程序；下例僅建立
同一個 dispatcher，不能與上述前景命令並行：

```powershell
$dispatchScript = (Resolve-Path '.\diagnostics\execute_chunked_movement_diagnosis.py').Path
$diagPath = (Resolve-Path $diag).Path
$goldenPath = (Resolve-Path $golden).Path
$dispatchArgs = @('-X', 'utf8', ('"{0}"' -f $dispatchScript), ('"{0}"' -f $diagPath),
    '--workers', '16', '--chunk-size', '200', '--max-chunk-wall-seconds', '50',
    '--child-timeout-seconds', '110',
    '--golden-result', ('"{0}"' -f $goldenPath), '--native-access-violation-retries', '2')
Start-Process -FilePath $python -WindowStyle Hidden -WorkingDirectory (Get-Location).Path `
    -ArgumentList $dispatchArgs -RedirectStandardOutput (Join-Path $diagPath 'dispatcher.stdout.log') `
    -RedirectStandardError (Join-Path $diagPath 'dispatcher.stderr.log') -PassThru
```

分階段接續沿用同一個 `$diag`，待前一程序結束才執行：

```powershell
$chunkOptions = @('--workers', '16', '--chunk-size', '200', '--max-chunk-wall-seconds', '50',
    '--child-timeout-seconds', '110', '--native-access-violation-retries', '2')
& $python -X utf8 .\diagnostics\execute_chunked_movement_diagnosis.py $diag @chunkOptions --phases sources build-candidates
& $python -X utf8 .\diagnostics\execute_chunked_movement_diagnosis.py $diag @chunkOptions --phases policy
& $python -X utf8 .\diagnostics\execute_chunked_movement_diagnosis.py $diag @chunkOptions --phases candidates sensitivity
& $python -X utf8 .\diagnostics\execute_chunked_movement_diagnosis.py $diag @chunkOptions --phases finalize report
```

`prepare` 固定 checkpoints、manifest、seeds 與 jobs。Existing plan 是之後階段
的權威來源；CLI 改參數不會重寫它。每個 job 以 configuration fingerprint
核對已完成結果，吻合才使用 cache；未完成 jobs 可繼續執行。

Simulation phases 也核對頂層 Python sources 與 chunk helper 的 SHA256。程式改變時會拒絕
沿用既有 plan，要求新的 output directory，避免混合不同 simulator 版本。
既有來源 checkpoints 只讀；執行後核對 hash 未變。不要為重用 cache 直接
編輯 plan 或 fingerprint。

診斷專用 evaluation 的 routing replay 是未插入／抽樣的空 buffer，容量設為 1
以降低配置量；ordinary evaluation 與訓練容量不變。相同診斷結果的 identity
測試已通過。這與 snapshot 無損壓縮、降低 workers 是資源配置調整，不代表
已證明先前 worker 中止的原因。每個 job 的 `progress.json` 每 50 movement
steps 記錄 heartbeat、耗時與累積送達量。Dispatcher 每 10 秒輸出 JSON
heartbeat，並原子更新 `dispatcher_progress.json`；每個 child 的 command、
stdout、stderr 與 exit code 分開保存在 `chunk_logs`，包含 native fault 的
`PYTHONFAULTHANDLER=1` 輸出。非零 exit／timeout 立即停止派發與新 chunk，
目前 children 最多待其設定的 timeout（本輪 110 秒），整體記 `FAILED`。只有下面明列的
native access violation 可進入有上限的 transaction 核對後重試。

`--native-access-violation-retries 2` 僅針對 `0xC0000005`，每 case 在同一
output 目錄累計最多兩次，重啟 dispatcher 不重置預算；設 0 可關閉。每次
必須先由獨立 `diagnostics/recover_chunk_manifest.py` 驗證 frozen sources／
checkpoints、own-job fingerprint、完整 gzip CRC／snapshot digest、controller
與 runtime prefix 連續、無 terminal，以及全部 pause invariants。只有回傳
`RECOVERED`／`VALID_UNCHANGED`、`native_retry_safe=true`、snapshot valid 且
`runtime_modified=false`，並與保存的 manifest interval 一致，才重入原 case。
更新較新的 snapshot transaction 時，只允許 chunk 恰好前進一次；原 manifest
備份、原 stderr／exit 與永久 recovery 記錄都保留，沒有重跑或修改 physics。
其他 Python 錯誤、timeout、驗證失敗或用盡預算仍立即 `FAILED`。

所有嘗試列於 metadata 的 `chunked_dispatcher.native_recoveries`、progress 與
events，包含未通過的 recovery；helper 另存自己的備份／紀錄。需要估算的
wall time 會明標估算，不把它當成科學量測。成功接續只代表保存的 transaction
可用，`native_cause_fixed=false`：不表示 native fault 原因已查明或修復。

### Policy case 0 的獨立完整等價性檢查

Dispatcher 的 optional golden gate 比對結果測量欄位。以下獨立標準庫工具
進一步解壓並逐 byte 比對 NPZ 的所有 `.npy` members，以及整份 reward JSONL，
另核對 reward intervals 連續且只有最後一步 terminal。ZIP／gzip 的時間戳
與壓縮容器 bytes 可以不同，陣列及 reward 內容必須完全一致，沒有數值容忍度。
`reference.history_transaction_id` 識別準備時讀取的 training-history transaction，
另列為 preparation provenance；該 ID 可以不同，所有 lambda／mu／weights／
counters 等參考數值仍保留比較，不能用這個例外略過數值參數差異。

```powershell
& $python -X utf8 .\diagnostics\verify_chunked_movement_diagnosis.py $diag `
    --golden-directory '..\results\movement_diagnosis\formal_20261209_v2\direct_cpu_probe' `
    --job-index 0
```

Report 為 `chunk_equivalence_policy_00000.json`。尚無 terminal `result.json`
時回 `PENDING`／exit 2；真正匹配為 `PASSED`／exit 0，不匹配或檔案錯誤為
`FAILED`／exit 1。單一 case 通過仍不代表整個矩陣已完成。

### 磁碟空間與失敗狀態

本輪曾實測 C: 剩餘 0 bytes，snapshot gzip 寫入拋出 `OSError 28`。使用者
明確授權後，`diagnostics/compress_completed_routing_audits.ps1` 只對已關閉的
routing audit 記錄做 NTFS 無損壓縮，保留路徑並逐檔核對前後 SHA256；本次
525 files 通過，當時約恢復 4 GB。這個數字是處理當下的量測，不是剩餘空間保證。
完整 audit 位於 `../results/movement_diagnosis/audit_storage_compression.jsonl`。

有明確授權且確認需處理的檔案已關閉時，才使用該腳本；不要壓縮正在寫入的
audit，也不要刪除來源 checkpoints、diagnosis snapshots 或修改 plan 來繞過錯誤。
先用 `Get-PSDrive C` 檢查空間，停止重複 dispatcher，再核對有效的 resume
snapshot／manifest pair。兩者缺少、fingerprint 不符或 checksum 不符會拒絕
接續，不能手動填入另一個 interval 假裝 transaction 完整。磁碟恢復後仍須
讀 exit code／stderr：後續 `0xC0000005` native fault 的原因尚未確認，不能
因曾經 disk full 就把所有中止一律歸因為空間不足。

### 只重新彙整／畫圖

```powershell
& $python -X utf8 .\run_movement_diagnosis.py --output-dir $diag --phase analyze
```

此階段只讀已產生的逐回合／候選結果並重建分析，不啟動 rollout。缺少某一
測試時，圖表與報告保留「尚未執行／資料不足」，不補造數值；完整結論須等
對應 simulation phases 與驗證完成。

## 輸出、統計單位與欄位母體

頂層保留 `diagnosis_metadata.json`、`diagnosis_plan.json`、固定 manifest、
`episode_results.jsonl`、`snapshot_source_results.jsonl`、`candidate_plan.json`、
`candidate_results.jsonl`、`sensitivity_results.jsonl`，以及 `progress.json`／
失敗時的 `last_failure.json`。每個 job 另有：

- `result.json`、`evaluation.log`。
- `trajectory.npz`：每個 movement interval 的 state／next state、proposed／
  critic command／actual action、位置、mask、reward、B/E 與外生 RNG digest。
- `reward_steps.jsonl.gz`：完整逐步 signed reward 分項、原始成本、固定參數、
  actual／reconstructed reward、量化後 replay reward 與核帳 residual。
- Source jobs 的 `snapshot_tNNNN.pkl.gz` 及各 snapshot 的候選與 Q1/Q2/minQ。

Candidate row 的 `B_mbit`、`energy_j`、`reward_sum`、empirical return 只涵蓋
**first-action 起至 terminal 的 suffix**；`complete_ee_mbit_per_j`、timely／late
送達與 DVP 則是**含還原 prefix 的完整 episode**。另保留 `prefix_B_mbit`、
`prefix_energy_j`、`episode_B_mbit`、`episode_energy_j` 及 `metric_populations`。
不能拿 candidate suffix B/E 重算 whole-episode EE，再誤認為不一致。

每個候選也保存 raw proposed action、48D masked critic command、真正送進
critic 的 raw/sin-cos encoded features、實際 actor-owned／all-controller
位移與 mask。飽和、截短與 FOV 指標應依其明示母體解讀；FOV 是 assigned
pair decision-boundary snapshots，不是按生成封包加權。

Random 的 3 seeds 先在 scene 內彙整，再與 actor 做配對差。Snapshot 的多個
候選與同 scene 不同時間都相依，信賴區間按來源 scene 分群。排序統計處理
ties／不足樣本；跨狀態 Q-return 相關性只是背景，不代替同狀態排序檢驗。

Channel 與環境外部 named RNG states 會跨策略嚴格核對。SR 的任務目標跟隨
policy-dependent RoI discovery，後續 SR trajectories 可能是內生差異，不能
一律假定為純外生軌跡。程式量測並報告首次不同步數及最大距離，保留實際
mission／SR 規則，不強制覆寫成另一策略的路徑。實際位置、LoS 判斷、range
與 bandwidth allocation 也可不同；配對 latent draws 不代表鏈路容量相同。

分析階段輸出四份 CSV：`policy_summary.csv`、`paired_scene_results.csv`、
`snapshot_ranking_results.csv`、`actor_random_delta_results.csv`；另有
`analysis_summary.json`、五類 `figures/*.png`／SVG 圖與繁體中文
`report_zh_TW.md`。內容包括 EE/B/E/DVP、reward 分項差、同狀態 ΔQ1-Δreturn、
ranking accuracy／correlation／regret 與 checkpoint 表現。

## 已驗證與待完成

本輪共 77 項針對性 tests 通過，涵蓋 reward 核帳、snapshot、flow、analysis、
chunk continuation、manifest recovery 與 dispatcher mock 排程；包含 native
recovery、history-provenance、CLI timeout、數值 reference 不符仍拒絕等測試。
其中 dispatcher suite 16 項、獨立 artifact verifier 5 項均通過。
這些測試不啟動訓練，也不能代替完整正式矩陣通過。
`../results/movement_diagnosis/smoke_20261209_v4` 已完成：

- 4 個 snapshots、20 個主要候選，actor suffix replay 全部完全相同。
- `no_training_updates`、`reward_reconciled`、`snapshot_replay` 均為 true。
- 8 次跨策略配對檢查通過，外生 RNG states 相同；這次 smoke 的 SR paths
  也實測相同，不能據此假定正式場景的 SR paths 必然相同。

初次 `formal_20261209` 使用 8 workers，在零個完整 policy jobs 完成時發生
`BrokenProcessPool`，metadata 保留為 `FAILED`；原因尚未確認。改用上述資源
配置與 4 workers 的 `formal_20261209_v2` 在本次文件核對時也已記為
`FAILED / BrokenProcessPool`，不能把任一嘗試寫成完成或已有正式比較結論。
詳細錯誤與階段保留在各目錄的 `last_failure.json` 與 metadata。

v4 沿用 v3 的固定 plan，改用可保存完整 runtime 的短命 process chunks。在 2026-12-09
13:18 的一次 dispatcher 嘗試記為 `FAILED`，policy case 0 尚未完整完成，
child exit 為 3221225477（`0xC0000005`）。先前 disk-full 已有明確證據，
這次 native fault 需另查，原因未定。有效 chunks 在 transaction 核對後接續；
policy case 0 現已完整跑到 500 秒，獨立 verifier 結果為 `PASSED`：

- NPZ 內 17 個 NPY members 的解壓內容完全相同。
- 500 筆 reward records，interval 0–499 連續，只有最後一步 terminal；
  解壓後 684912 bytes 完全相同，SHA256 為
  `6dd67b3198fb250076f89f6708d63019af69510494b682ba0e8ee496889d201d`。
- 結果測量與數值 reference 相同；只有 history transaction ID 不同，已單獨
  記錄 provenance，沒有把這個 ID 當作 reward／physics 的量測差異。

完整對帳保存在 v4 的 `chunk_equivalence_policy_00000.json`。這只驗證一個
policy case 的 chunk／unchunked 等價性，正式矩陣與整體成因判讀仍未完成。

後續 bounded parallel batch 在 `sources:8` 的 native AV 用盡重試預算，
metadata 保留 `FAILED`，累計有 23 個驗證後的 recovery events。來源 8 是
D、scene 2、RoI 4；成功完成的 RoI 2 sources 也曾發生 native faults，因此
不能把它描述成「只在最高 RoI 場景發生」。當時記憶體 probe 約有 32 GiB
全機可用，不支持以全機 RAM 耗盡解釋該次中止，仍未查明 native fault 的原因。

最後的隔離嘗試只跑 A、scene 2、RoI 4，從第 0 秒不中斷執行整集，不載入
chunk resume；仍在第 350 秒、約 86.031 秒 wall time 發生 native AV，trace
指向 `Simulator.py:2242` 的 `_active_link_capacity_profile`。這個 case 仍有
診斷 hooks 與預定 source snapshot capture，所以它既不能證明診斷程式無關，
也不能據此認定是環境／NumPy 問題。當前正式執行在此停止，保留所有部分資料
與錯誤，不把失敗案例當作沒有必要的場景而略過。
原始單程序 native trace 保存在 v4 的 `native_crash_single_source_02.txt`。

失敗後另以純標準庫核對所有 frozen inputs：116／116 source files、12／12
checkpoint files 的 SHA256 全部相符。完整 `models.pt` bytes 未變，包含其
serialized actors、critics、targets 與 routing models；未載入／改寫任何 tensor。
獨立紀錄為 `post_failure_integrity_audit.json`。這次 audit 不改 diagnosis metadata，
metadata bytes 前後相同、正式狀態仍是 `FAILED`，也沒有寫入正式 finalizer 的
`checkpoint_sha256_after` 或宣稱正式驗證已完成。

| 母體 | 目前完整 jobs | 原定 jobs |
| --- | ---: | ---: |
| Policy comparison | 1 | 180 |
| Snapshot sources | 2 | 12 |
| Main candidates | 0 | 240 |
| Target smoothing sensitivity | 0 | 20 |

正式 policy comparison 目標仍是 180 jobs；ranking、sensitivity、完整圖表與
主因判讀待成功執行後完成。這些 smoke／工程驗證不代表 actor 已優於 random，
也不代表已確認 critic 或 reward 取捨是主因。只更換 execution backend 可依
上述方式沿用 v4 的完整 cache；改變 frozen simulation 時才建立新目錄，
以其最終驗證與分析報告為準。
