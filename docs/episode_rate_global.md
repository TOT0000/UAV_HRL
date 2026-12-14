# episode_rate_global：全系統回合違反率比較版本

這是 opt-in 的比較版本，尚無證據顯示能改善 EE、DVP 或 critic。`legacy` 是預設；原 A/D checkpoint、結果與 GPU Python 環境不變。新增模式同時改了成本、時間軸、routing gamma、狀態與 replay 契約，後續成效不可單獨歸因於其中一項。

## 已核對的實作與數學

本次正式約束是對 `N_episode>0` 的回合等權平均 DVP 不超過 5%。令 `I=1{N>0}`，在 `P(I=1)>0` 時，約束 `E[D-.05 | I=1]≤0` 與 `E[I(D-.05)]≤0` 有相同可行集合；兩者的乘子數值和更新時間尺度不必相同。全無 eligible 的分布，條件平均未定義，應顯示「無樣本」，不能顯示達標。

沿用 Complete EE 的 Dinkelbach 子問題，`F_move=B_complete_Mbit−lambda_EE E_move_J−P_C9−P_COM`；其他實際非延遲項沿原路徑。以非條件化、零樣本回合成本為零的等價約束寫作：

`max_pi E[F_move]`，subject to `g(pi)=E[I(D-.05)]≤0`。

對固定正尺度 K，可寫 `L=E[F]−mu*K*g`。routing 的非延遲收益保留實際完整送達 useful bits（準時＋晚到）除以 10000；與附件的「只有 timely」推測不同。原 `gs_reachable` 的收益為全 sender 共享，每 slot 的系統總收益只加一次。

每個 .25 秒 slot，取**同一 deadline cohort** 的 `n_k,v_k`，沿用既有 `(start,end]` 與事件時間容差。這不是先註冊 eligible、之後才新增 violation 的 event-time counter 差值。累計 `N_k,V_k` 從零開始，`D_k=V_k/N_k`，初期 `N_k=0` 暫定零。

`c_k=D_(k+1)−D_k−.05*terminal_k`；只有終點已觀測 `N>0` 才扣 `.05`。因此 `sum(c)=D_episode−.05`；全零 eligible 的整集成本為零。四個 slot 聚合 `C_t=sum(c_k)`，允許負值，沒有逐秒比率平均，也沒有偷用 final N。

movement 為 `F_move−mu*K_move*C_t`，舊 `−mu*V/10` 在新模式完全停用。routing 分開訓練 `Qr` 的原非延遲收益與 `Qc` 的 `K_route*c_k`，選擇 `Qr−lambda_cost*Qc`。輸出、target 和 loss 均不把 Qc 視為機率，不裁切負值。

兩層乘子是不同 state，回合內固定，回合末各自更新 `x_after=max(0,x_used+eta*(D−.05))`。`N=0` 跳過兩者，並排除 episode 平均。在上式 scaled constraint 座標，此更新相當於步長 `eta/K` 乘上 `K*(D−.05)`；有效係數 `alpha=K*x` 的更新為 `K*eta*(D−.05)`（含零下界投影）。只把 K 放大 a 倍時，初值與 eta 都除以 a，才保持有效懲罰動態。跳過無樣本回合，可解釋為只在 eligible 樣本上更新／正的更新頻率預條件；不應宣稱乘子與未條件化每集梯度的時間尺度相同。

## 新舊契約

| 項目 | legacy | episode_rate_global |
|---|---|---|
| 移動層成本 | interval V/10 | K_move × signed C_t |
| 路由成本 | 逐封包 path violation | K_route × signed c_k |
| 路由時間軸 | 原 packet decision／結束 | 每 slot、每 sender；真 episode terminal |
| movement/routing gamma | 1 / .99 | 1 / 1 |
| movement state | 619 | 623 |
| routing state | 143 | 147 |
| checkpoint 版本 | 40 | 42；跨模式及舊強制 WAIT 的 v41 拒載 |

movement 附加 `[V/1e5,N/1e5,(K_move*mu)/1e4,lambda_EE/.001]`，沿用既有回合剩餘時間。routing 附加 `[V/1e5,N/1e5,(K_route*lambda_cost)/1e4,episode_remaining_time/500]`。原 routing 只有 HOL deadline，**沒有回合時鐘**，故新模式補上它。固定尺度均記入 metadata，不 clip context。

collection 存 pre/post 原始 int64 V/N、signed cost、terminal、mode、K。每次 replay sample 以 update 的參數同時重寫 current/next context；movement 也同步 lambda_EE。actor、target actor、online/target critic 因此使用同一組當次參數。這補足新增成本的必要 context，不代表原本壓縮 observation 已變成完整 Markov state。

路由先暫存本 slot，等下一個 slot 經過實際 mobility、channel、角色準備後，才以其真正 decision observation/mask 填入 next_state。最後 slot 直接 terminal，不因換 HOL、封包送達或封包逾期停止全域鏈。**v42 已移除 v41 新增的空 HOL 強制 WAIT**：空隊列沿用 legacy 合法 mask、選擇順序、互選限制與 held action，同 slot 後續生成或抵達的真實封包可以使用預選鏈路。只有原規則真正沒有合法轉送候選時才 forced WAIT。dense-slot 學習資料不再改變傳輸服務規則；空隊列的控制動作不會捏造 packet-routing 歸因或假封包。

控制契約為 `legacy-preselection-held-slot-v1`。receiver lock、partial transmission、容量分配、連續事件時鐘、感測與生成規則均沿用引擎，legacy 本身未修改。原 v41 工程結果保留，不能視為此契約的相容續訓。

同一 c 可作 16 個 sender 的團隊學習訊號；ledger 只 advance 一次，系統成本不乘 16。SR 逾時仍由全系統 cohort 納入，並非建立虛構 packet-routing decision。

## 輸出與保護

新模式預設只存 episode 彙總與有界的 critic loss 尾段。原逐封包／完整舊診斷 collectors 在新模式拒絕啟用；明確的 `--record-reward-steps --episode-rate-diagnostic-episodes 1 --episode-rate-diagnostic-max-records 20` 只輸出指定回合前 20 個 movement reward 分項。這不是逐封包輸出。legacy logging 行為不強制更改。

新模式僅支援未加 shaping 的 `td3_dinkelbach + Safe-DDQN`、500 秒、1 秒 movement、.25 秒 routing、`gs_reachable` 與 20 秒 `new_roi_periodic`。其他組合提早報錯。checkpoint 保存 K、eta、初值、schema、raw replay 和 lifecycle；舊 checkpoint 不會補零假裝新模式相容。

## 校準與執行

K 的 TRAIN-only 來源、配對規則、不足判斷及實際數值見 [校準紀錄](episode_rate_global_calibration.md)。一般訓練入口要求 `ready_for_training=true` 且兩層都 `CALIBRATED`，不以任意 epsilon 補出 K，也不能用手動數值繞過校準檔 guard。

另有獨立、必須明確接受 `predefined_experimental` 尺度的 [有限預算 pilot](episode_rate_preselection_pilot_scale.md)。其 K_route 由預定 TRAIN 參考的完整 500 秒原非延遲收益中位數決定，**不代表候選敏感度校準成功**；原 `INSUFFICIENT` 與 `ready_for_training=false` 保持不變。pilot 固定 D 組正式 2,000／10,000／10,000 movement-step 門檻，最多 40 回合／20,000 movement steps，先通過共同命令 500 秒物理一致性才允許訓練。重現命令及測得結果另存獨立 `results/episode_rate_preselection_pilot/20261209_v1`，不覆寫原 v41 或 A／D 結果。

資料來源的命名須區分：既有 v6 場景 ID 原本含 `validation`，本次按 source scene 預先重劃校準 TRAIN `[0,3,6]` 與校準 validation `[1,2,4]`。這裡的 TRAIN 是**本次校準用途**，不是原 TD3 的 training replay；場景 0/3/6 之後不可再當作未參與選參的外部驗證場景。

以下在專案目錄執行。獨立 CPU runtime 已存在，launcher 不修改原 GPU 環境。結果均使用新目錄；校準工具和 smoke 遇到既有非空目錄會拒絕覆寫。

```powershell
Set-Location 'C:\Users\admin\Desktop\112503003\UAV_HRL'
$cpuRuntime = '..\results\delay_dual_diagnosis\20261209_v1\cpu_torch_runtime'

# 真正 routing 候選，固定 continuation，不做訓練更新；每個 tail 跑到500秒。
..\envs\uav_hrl\python.exe -X utf8 diagnostics\collect_routing_rate_calibration.py `
  --formal-dir '..\results\movement_diagnosis\formal_20261209_v6' `
  --output-dir '..\results\episode_rate_global\route_candidates_reproduce' `
  --runtime $cpuRuntime --groups A --scenes 0 3 6 --snapshot-time 50 --workers 3

..\envs\uav_hrl\python.exe -X utf8 diagnostics\calibrate_episode_rate_global.py `
  --movement-formal-dir '..\results\movement_diagnosis\formal_20261209_v6' `
  --route-records '..\results\episode_rate_global\route_candidates_reproduce\route_records.jsonl' `
  --output-dir '..\results\episode_rate_global\calibration_reproduce'

# 500秒整合 smoke；只有測試把啟動門檻提早，確保真的跑critic與actor更新。
..\envs\uav_hrl\python.exe -X utf8 -X faulthandler diagnostics\cpu_diagnosis_launcher.py `
  --runtime $cpuRuntime --proof '..\results\episode_rate_global\smoke_reproduce_runtime.json' -- `
  diagnostics\smoke_episode_rate_global.py `
  --calibration-file '..\results\episode_rate_global\calibration_reproduce\calibration.json' `
  --output-dir '..\results\episode_rate_global\smoke_reproduce' --seed 20261219
```

若 route 校準不足，正常 smoke／訓練入口會報錯。可在**工程測試腳本限定**加 `--allow-uncalibrated-test-scales`：僅以 `K_route=1, lambda_cost_initial=1, eta_route=1` 的單位座標驗證有號成本、更新、500 秒終點和 checkpoint，**不是研究用 K 的校準，也不是可用訓練參數**；它不修改 calibration JSON，正常訓練入口沒有這個 fallback。movement 仍需使用已識別的 TRAIN 尺度。

只做工程測試的實際獨立目錄為 `results/episode_rate_global/smoke_20261209_unit_route_v2`。下列續跑命令只增加一個完整 500 秒回合，用來核對完整狀態恢復；不是長訓練：

```powershell
$engineeringDir = '..\results\episode_rate_global\smoke_ENGINEERING_REPRODUCE'
# 從頭測試：必須使用尚未存在／非空的新目錄，且明確承認 route 尺度未校準。
..\envs\uav_hrl\python.exe -X utf8 -X faulthandler diagnostics\cpu_diagnosis_launcher.py `
  --runtime $cpuRuntime --proof '..\results\episode_rate_global\smoke_engineering_runtime.json' -- `
  diagnostics\smoke_episode_rate_global.py `
  --calibration-file '..\results\episode_rate_global\calibration_20261209_fixed6_service_v2\calibration.json' `
  --allow-uncalibrated-test-scales --output-dir $engineeringDir --seed 20261219

# 再從剛產生的 ep_0001 完整狀態續跑一集。
..\envs\uav_hrl\python.exe -X utf8 -X faulthandler diagnostics\cpu_diagnosis_launcher.py `
  --runtime $cpuRuntime --proof '..\results\episode_rate_global\smoke_resume_runtime.json' -- `
  diagnostics\smoke_episode_rate_global.py `
  --calibration-file '..\results\episode_rate_global\calibration_20261209_fixed6_service_v2\calibration.json' `
  --allow-uncalibrated-test-scales `
  --output-dir $engineeringDir --seed 20261219 --resume
```

取得**兩層均已校準**的檔案後，以下是 D 時序的正式比較命令；A 可將 `--movement-ablation D` 換成 A。**本次沒有執行長訓練。** 先檢查 readiness，防止把尚未校準的測試尺度帶進研究結果：

```powershell
$scaleFile = '..\results\episode_rate_global\calibration_reproduce\calibration.json'
$scaleConfig = Get-Content -LiteralPath $scaleFile -Raw -Encoding UTF8 | ConvertFrom-Json
if (-not $scaleConfig.ready_for_training) { throw '校準不足：尚無可用的正式訓練設定，請勿代填K。' }
..\envs\uav_hrl\python.exe -X utf8 -X faulthandler diagnostics\cpu_diagnosis_launcher.py `
  --runtime $cpuRuntime --proof '..\results\episode_rate_global\train_D_runtime.json' -- `
  run_experiment.py td3_dinkelbach --episodes 1500 --episode-seconds 500 `
  --seed 20260817 --checkpoint-interval 50 --movement-ablation D `
  --task-reassignment-trigger-mode new_roi_periodic --task-reassignment-interval-seconds 20 `
  --routing-mode gs_reachable --mutual-next-hop-guard on `
  --delay-constraint-mode episode_rate_global --episode-rate-calibration-file $scaleFile `
  --output-root '..\results\episode_rate_global\train_D'
```

可重跑單元／整合契約測試：

```powershell
..\envs\uav_hrl\python.exe -X utf8 diagnostics\cpu_diagnosis_launcher.py `
  --runtime $cpuRuntime --proof '..\results\episode_rate_global\tests\reproduce_runtime.json' -- `
  diagnostics\run_episode_rate_tests.py '..\results\episode_rate_global\tests\reproduce_result.json'
```

實測結果和已知限制另見結果目錄報告。不得把整合 smoke 的 EE／DVP 當作正式成效比較。
