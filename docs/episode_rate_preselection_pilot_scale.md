# 空隊列預選比較：探索性尺度與 checkpoint 契約

本輪尺度是 `source=predefined_experimental` 的起始設定。原 routing 候選敏感度校準維持 `INSUFFICIENT`，原 `ready_for_training=false` 未變。恢復轉送能力、成本守恆或 codec 測試通過，均不是 EE 或 critic 改善的證據。

## 事先定義的 TRAIN 參考

取既有 `formal_20261209_v6` 的 A／D ep200 frozen actor、各自 frozen routing，在原校準 TRAIN scene indices `[0,3,6]` 的完整 500 秒路由非 delay return，六筆等權取 median。沒有依候選非零差異篩選，沒有使用校準 validation indices `[1,2,4]`。原 scene ID 的 `validation:` 字首沿用更早 movement diagnosis 的命名；這裡 TRAIN／validation 是 episode-rate 校準契約中事先固定的 source index 分割，不能按該字首重新判定。

既有原始重播由 t=50 跑到真正 t=500。使用完整回合的 `episode_B_mbit`，先核對其等於 `prefix_B_mbit+B_mbit`，並核對既有 tail return 等於 `tail_B_mbit*100`。`gs_reachable` 原收益為共享的準時加晚到完整 useful bits／10,000，故完整 500 秒 return 為 `episode_B_mbit*100`。沒有把 450 秒 tail 冒充整回合。

| Frozen reference | scene 0 | scene 3 | scene 6 |
|---|---:|---:|---:|
| A ep200 | 10,672.516053 | 18,653.415998 | 22,587.035671 |
| D ep200 | 9,777.274808 | 17,998.233709 | 30,075.717748 |

因此 `F_ref=K_route=18325.82485371962`。完整來源路徑、checkpoint 與原始 JSON 的 SHA256、prefix／tail 對帳值見 `results/episode_rate_preselection_pilot/20261209_v1/scales/predefined_experimental.json`。`load_pilot_scale()` 重新驗證來源雜湊，輸出檔案不可覆寫。

## 起始值與單位

| 層 | K | multiplier 初值 | eta | 初始有效係數 K×multiplier | K×eta |
|---|---:|---:|---:|---:|---:|
| movement | 309.37682987481605 | 0.1 | 0.3159483684856975 | 30.937682987481608 | 97.74710464622534 |
| routing | 18325.82485371962 | 1 | 0.05 | 18325.82485371962 | 916.291242685981 |

routing multiplier=1 時，DVP 差 0.01，整回合加權 cost 差 183.2582485371962，即參考完整回合收益的 1%。這只是明確的單位與起始尺度，沒有證明最適或代表候選敏感度。表中 `K×eta` 尚須乘上當集 `(DVP−0.05)`，不能直接當作每集的實際更新。

## 限制與接口

`episode_rate_pilot.py` 提供三個接口：`build_predefined_pilot_scale(formal_dir,output_file)` 建立不覆寫的來源契約；`pilot_training_overrides(scale_path,episodes=40,accept_predefined_experimental=True)` 嚴格驗證 artifact 並回傳 TrainingConfig 欄位；`validate_pilot_training_config(config,scale_path,accept_predefined_experimental=True)` 核查 D 組正式門檻與實驗上限。

pilot 固定 500 秒、0.25 秒 routing slot、20 秒重分配、sin/cos movement critic、critic=2,000、actor=10,000、actor behavior=10,000 movement steps；最多 40 集／20,000 movement steps、單 training seed。工程 smoke 若降低門檻，必須另標工程測試，不能使用此正式 pilot validator 冒充學習對照。新舊 state 維度不同，即使 named seed 相同，網路初始化也不保證逐元素相同。

一般 `run_experiment.py` 的 episode-rate 入口仍要求正式可用的校準檔，不接受本探索性檔案，也不允許用六個手動數值跳過 `ready_for_training` guard。來源不明的直接 API 設定預設 `unspecified`，不自稱已校準。若在正式校準檔載入後顯式修改參數，記為 `calibrated_with_explicit_overrides`，不能把覆寫值當成原已校準值。

正常 CLI resume 在任何 reconciliation 或寫檔之前，要求 global run 的來源為上述兩種 calibrated 來源、有原 calibration artifact 的 64 位十六進位 SHA256、且沒有 pilot 上限。`predefined_experimental` 必須經獨立 bounded pilot runner 恢復；工程／來源不明的 run 不可透過正常 CLI 擴成正式長訓練。Legacy resume 沒有新增欄位要求。之後原有 checkpoint preflight 仍核對 schema 42、物理控制契約、參數、replay 與其他續訓條件。

schema 42 存 `legacy-preselection-held-slot-v1` 及尺度來源／artifact SHA256／pilot 上限。舊 schema 41 的模型載入與完整續訓皆拒絕；本輪未實作自動或顯式 weights-only 遷移。Legacy schema 40 未加必填欄位，A／D 的有效設定字典回歸測試仍與 archived baseline 完全相同。

已完成 isolated CPU 測試包括 pilot 接受／預算／來源不可改寫、v41 拒載、v42 metadata、實際 model＋full resume 的 optimizer／RNG／replay round trip 及恢復後繼續更新。這些證據只支持工程契約；完整固定命令物理一致性與短程效能由本次獨立實測結果判定。

## 有界的離線 Bellman 檢查

`diagnostics/inspect_preselection_critic.py` 對每組自己的 ep40 model＋full checkpoint 唯讀取樣最多 256 筆 movement replay；使用相同的局部 sample／smoothing noise seed `2026120929`，保存實際 indices、對應全域 movement steps、noise、target actions、分項 reward／cost、Q1／Q2、target Q 及 TD error。兩組歷史狀態仍不同，不稱作同狀態比較。

reward 使用原 `ReplayBufferJoint._reward_numpy`，以 checkpoint 當前 lambda／mu 重標；mu 的 primary 為 `training_state.td3_delay_cost_state.current_mu_delay`，透過正式 `TD3DelayCostState.from_training_state(require_state=True)` 驗證，並要求 metadata 的整個 dual record 相同，不用 flat mu 假設或缺值補零。global context 同時以原 helper 重建 current／next 參數及 V/N，target smoothing 沿用原 target actor、noise／clip、角色 mask 與動作投影。當前參數是完成該集後的狀態，可能與該集最後一次歷史 optimizer update 的參數不同，工具會明列此時間點。

工具只配置至多 256 列的獨立 replay 與離線 network，沒有建立原大 replay 或 optimizer，不恢復原 RNG，也不呼叫 backward／update／環境 rollout。原 checkpoint 各檔 SHA256 前後核對，model/full 的六個 movement networks 需完全一致；離線權重與 process Torch RNG 亦需保持不變。輸出已存在則拒絕覆寫。工程測試包括真正 temporary model/full codec 的端到端讀取，沒有對原模型作診斷訓練。

結果只描述歷史 replay 中，在當前重標規則與 target networks 下的 Bellman 殘差，不是精確 Q 真值、held-out 動作排序或學習改善。小 TD error 不能排除 target network、資料覆蓋、共同學習或 continuation 的問題。

兩組 ep40 checkpoint 完成後，可在 UAV_HRL 目錄各執行一次（以下為 legacy；新組將路徑中的兩處 legacy 換為 episode_rate_global，使用全新的輸出路徑）：

```powershell
..\envs\uav_hrl\python.exe -X utf8 diagnostics\cpu_diagnosis_launcher.py `
  --runtime '..\results\delay_dual_diagnosis\20261209_v1\cpu_torch_runtime' `
  -- tests\test_preselection_critic_inspector.py

..\envs\uav_hrl\python.exe -X utf8 diagnostics\cpu_diagnosis_launcher.py `
  --runtime '..\results\delay_dual_diagnosis\20261209_v1\cpu_torch_runtime' `
  -- diagnostics\inspect_preselection_critic.py `
  --full-checkpoint '..\results\episode_rate_preselection_pilot\20261209_v1\legacy\checkpoints\full\ep_0040' `
  --output '..\results\episode_rate_preselection_pilot\20261209_v1\critic_bellman\legacy_ep0040' `
  --samples 256 --sample-seed 2026120929 --noise-seed 2026120929
```
