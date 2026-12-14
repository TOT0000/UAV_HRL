# Movement 診斷的 reward、action 與 bootstrap 契約

本文件稽核目前 A/D 的 Dinkelbach movement 路徑；診斷不修改訓練 reward、
policy、optimizer 或既有 checkpoint。下列「已確認」指程式路徑與針對性測試，
不代表已證實某個因素造成 Complete EE 下降。行號為稽核時位置；加入診斷 hook
可能使行號移動，應同時以列出的函式名稱定位。

## 已確認：Complete EE 與完整 reward

Complete EE 是 GS 完整送達的 useful Mbit／所有 UAV 的 mobility joules。
分子包含 timely 與 late useful bits；FOV 的 useful payload 已乘上 capture-time
coverage，COM 使用完整 payload。分母包含 actor 未控制的 Search/Hover 推進能量，
不是只計 actor-controlled UAV，也不是通信能量。

- `HRL_task_aware.py:1506`，`_movement_complete_useful_bits` 核對
  `complete = timely + late`。
- `HRL_task_aware.py`，movement interval 的 `interval_energies.sum()`、
  episode metrics 中 `safe_energy_efficiency(total_all_useful_mbits, episode_energy)`。
- `Packet_scheduler_v1.py`，`packet_useful_bits_for_routing_progress` 定義 FOV
  physical bits 乘 capture coverage。
- `object.py:131`，`apply_movement_proposal` 用實際位移計 mobility energy。

每個一秒 movement interval 的完整線上 reward 為：

```text
r = B_complete_Mbit - lambda_EE * E_move_J
    - P_C9 - P_C10_if_enabled - P_COM
    - mu_delay * first_time_deadline_violations / cost_scale_packets
    + weighted_LLM_extra + potential_shaping + weighted_RND_bonus
```

`HRL_task_aware.py:1878` 的 `_interval_reward` 與
`HRL_task_aware.py:1920` 的 `_movement_constraint_penalty_total` 是基礎真實路徑；
外部 shaping 在 interval reward 之後相加。A/D 的 LLM、potential、RND 都關閉，
C10 仍計算診斷值但 deduction 為零。Configured C10 weight=1 不代表它已啟用。

幾何 raw cost 由 `centralized_movement.py:689` 的
`movement_constraint_penalties` 產生：C9 是 `1-clip(b1*h/(d+eps),0,1)`；
COM 是 `max(0,(d_3D-380)/250)`。每一 task type 先按當下 assigned pairs 取 mean，
然後以目前 constants 的 weight 加權；COM 沒有額外上限。它們不是除以 500 的
episode mean，也不是 pair raw sum。C10 只有啟用時才扣除。

`B` 的物理單位是 Mbit、`E` 是 J、lambda 是 Mbit/J；geometry、normalized
violation count 及 shaping 是另加的 reward score 項，完整 reward 不宜直接當作
具有純物理意義的 Mbit。Delay scale 預設 10 packets，扣的是違規數除 scale，
不是每秒 DVP。

完整 reward 沒有額外 final scaling/clipping；固定參考下仍可能是負數。
`base_movement_reward`／step record 的 `reward_before_constraint_penalties`
只含 `B-lambda*E`，不可代替完整 reward。

## 已確認：線上記錄、replay 與參數時點

`reward_step_record_sink` 已保存：B、E、lambda 及 lambda*E；deadline eligible／
violated counts；mu、scale、normalized／weighted delay cost；各 penalty 的 raw、
configured weight、enabled、deduction；基礎 objective、完整 interval reward；
三種已加權 shaping；最終 `final_training_reward` 及 terminal。

`final_replay_reward` 在這份線上記錄中是 `final_training_reward` 的 alias。
它不是將來某次 critic update 抽到這筆 transition 時的精確 reward：

- `utils_update_v2.py:213` 起，ReplayBufferJoint 以 float32 儲存 B/E/geometry，
  另外保存原始整數 deadline counts。
- `utils_update_v2.py:385`，`_reward_numpy` 每次按**該次更新**的 lambda/mu
  重建 reward；沒有沿用 collection 時的固定 reward label。
- `utils_update_v2.py:449` 將重建值轉為 float32。這是量化，不是 reward clip。
- RND 有額外的當前 predictor bonus 路徑；collection-time bonus 不足以重建
  之後的 RND reward。A/D 沒有這個問題。

Lambda 每 50 集以 block complete B／mobility E 更新
（`dinkelbach_blocks.py:232`，`record_episode`）；mu 每集以
`max(0,mu+eta*(system_DVP-.05))` 更新
（`HRL_task_aware.py:648`，`TD3DelayCostState.update_after_episode`）。
Routing 的 `lambda_cost` 是另一份 Safe-DDQN state，不能只因數字有時相同就
當作 movement mu 的來源。Evaluation 會凍結各 state。

| 來源 | 時點／可用目的 |
| --- | --- |
| Step record `lambda_EE`、`mu_delay` | 該 interval 實際使用值 |
| `training_state.lambda_used_log[-1]`、`mu_delay_used_log[-1]` | 該 checkpoint 最後一集 learner 使用值；用於解釋 critic 訓練目標 |
| Checkpoint `experiment.lambda_ee`／`dinkelbach_state.current_dinkelbach_lambda` | episode 結束後的 current／after 值，供後續 episode 使用 |
| Checkpoint `experiment.td3_delay_cost_state.current_mu_delay` | episode 結束後的 mu；不一定是最後一次更新 critic 時使用值 |

尤其 ep50/100/200 的 lambda 可能剛在存檔前改變。測試一可用共同 routing
checkpoint 所屬的 after 參數作明確標示的共同固定參考；測試二不能直接把
after 值誤稱為該 critic 已受訓的精確 target。若缺少 used logs，應列出缺失及
替代來源，而非悄悄以 after 取代。歷史上 lambda/mu 持續改變也意味 critic
未必已收斂到最後那一組參數；這是 Q 絕對校準解讀的限制。

本次 `run_movement_diagnosis.py` 的 `_reference` 也實作了不依賴 full checkpoint
used logs 的具體復算：先以 commit metadata 與 CSV SHA256 取得一致的
`training_history.csv`，從該 run 設定的 initial mu 開始，依 CSV 各集的
`system_violated_packets/system_eligible_packets` 及 checkpoint 的 eta/target
逐集套用同一個 dual update；eligible=0 時跳過更新。重建的 checkpoint-after
mu 必須在 `1e-12` 容差內符合 metadata 的 `current_mu_delay`，才取最後一集
更新前的值作 `last_critic_update_episode_used`。Lambda-used 與 routing
lambda-cost-used 則直接取該集 CSV 欄位，不把 routing lambda 當 movement mu。
輸出保留 history transaction ID、after 值及參數時點標籤。

已對 A/D 的 ep200 metadata 與已提交 CSV 唯讀核對此復算。這個分支只適用於
目前已確認啟用 TD3 delay cost、固定 eta/target、無額外人工修改 dual 的 A/D
run；不能直接套到停用 cost、改過 dual 更新規則或 prefix 不完整的歷史資料。
測試一採共同 A ep200 的 after 參考；測試二分別採各自 checkpoint 的 used
參考。兩種測試的 reward 數字因此具有不同參數語意，不能跨測試混為同一尺度。

## 已確認：動作表示與角色控制

Actor 為 tanh 的 48 維 raw command；每 UAV 是 speed、heading、vertical。
`td3.py:261` 的 `decode_action` 將它們轉為水平 0–10 m/s、角度 pi*h、
垂直 -2–2 m/s。零 raw speed 是 5 m/s，零 heading 朝 +x。

1. Warmup 從獨立 movement exploration stream 對 48 維抽 uniform[-1,1]，
   見 `HRL_task_aware.py` 的 `warmup_random` 分支。不能用 Cartesian uniform
   velocities 或每軸 Gaussian 來替代這個基準。
2. Actor behavior 可加原有 Gaussian noise。`centralized_movement.py:566`
   的 `project_action_domain` clamp speed/vertical，週期 wrap heading。
3. `project_joint_action` 再按當下的 true movement mask，把非 policy-owned
   block 設為 HOVER command。Replay 保存這個 projected noisy policy command，
   不是物理邊界截短後的實際位移。
4. Search Path Manager 在解碼後覆蓋 Search 的 velocity commands；Hover
   保留既有控制。隨機策略與 actor 的診斷都必須保留這個邏輯。
5. 地圖、高度、gateway 投影可能再截短物理位移；須分別保存 proposed、
   critic/replay command 與 actual displacement，不能混作同一標籤。

`movement_action_encoding.py:50` 的 `encode_critic_action` 只在 critic 內
把 heading 換成 sin/cos，沒有修改環境命令，也沒有新的統計正規化。
Raw critic action features 48 維，sin/cos 64 維。所有 Q 路徑共用
`td3.Critic.forward` 的編碼；候選 rollout 應把 projected command 餵入原模型，
不能先另行換成 64 維再餵給會自行編碼的 critic。

已檢視 A/D factory、Actor/Critic 與 observation builder：沒有 learned running
observation/reward normalizer。位置、energy、log backlog、remaining time 有
固定的特徵縮放／裁切，見 `centralized_movement.py:333`；這些依 checkpoint
相同的環境與 horizon 使用。其他 LLM/RND 方法的統計不在本次 A/D 範圍。

## 已確認：gamma、terminal 與 Q 目標

Factory 的 movement gamma=1（`experiment_config.py:995`）。最後一個 movement
interval 直接記 `done=True`；Replay `not_done=1-done`
（`utils_update_v2.py:306`），TD3 target 為
`r+gamma*not_done*Qnext`（`td3.py:34,474`）。本路徑沒有把正常 500 秒終點
另標成可 bootstrap 的 truncation；state 也含 remaining time。

因此 rollout 到原 episode 終點時，gamma=1 的 empirical return 就是剩餘
完整 reward sum，終端不應補待檢驗 critic 的尾端估值。若只跑到較早的時間，
或以短 smoke horizon 代替原 500 秒，則不是該原始 Q 的精確真值。

Actor 更新最大化 Q1（`td3.py:512`）；target 使用雙 Q 的 min，加原有 target
policy smoothing noise（`td3.py:450–475`）。「第一步候選，之後 deterministic
actor」不是訓練時 smoothed target policy 的完全相同分布；應明示差異，主要
檢查同狀態動作排序，不能把跨狀態絕對誤差單獨當作 critic 錯誤的證明。

## 獨立 reward 核帳 API

`movement_diagnosis_reward.py` 不改任何既有訓練函式：

```python
parts = record_to_reward_components(step_record, reference=None)
summary = summarize_discounted_records(parts_sequence, gamma=1.0, start_step=150)
```

`record_to_reward_components` 以實際 `final_training_reward` 作 `reward_actual`，
回傳完整 signed terms、未加權成本、參數及 `reconciliation_residual`。
`reward_before_processing`／`reward_reconstructed` 是分項獨立相加的診斷值；
實際值不會因對不上帳而被覆寫。幾何權重與當前 constants 對帳，C10 使用
實際 enabled flag；負號已包含在 energy/geometry/delay term 中。

同一組係數下的 float32 replay 計算另存
`reward_replay_float32_reconstructed`，並與真實 `_reward_numpy` 測試逐值核對。
非零 RND bonus 時此欄為 null，標明需要當前 runtime 才能對齊。

Reference 字典接受 `lambda_ee`、`mu_delay`、`cost_scale_packets`、
`delay_cost_enabled` 及 effective `weights`；weight keys 是 c9/c10/com，
也接受 com_range。A/D 應傳 effective C10=0，不是 configured C10=1。
只新增 `reference_*` 分項與重算 reward；這是同一批行為的離線計分，不是
移除 penalty 後重新訓練或重新 rollout 的效果。

現有 A/D step sink 缺少 delay-enabled 欄，模組按該路徑的預設 True 處理；
若診斷另有 `--td3-delay-cost off`，呼叫端須把實際 config 的
`td3_delay_cost_enabled` 明確附入 record，不猜測 enable 狀態。

`start_step` 是 zero-based 的絕對 movement interval；會排除較早 records，
以 `gamma**(interval-start_step)` 計尾端回報。輸入須從該步連續，terminal
只能在最後；未見終端會保留 `bootstrap_allowed_at_end=True`，不擅加尾值。
Summary 也檢查 reward 參數是否整段凍結。完整 EE 的 snapshot 前累計 B/E
由呼叫端另存，再與尾段 B/E 合併；不能把 tail EE 當整集 EE。

## 驗證與推論的界線

`tests/test_movement_diagnosis_reward.py` 驗證真實 `_interval_reward`、
float32 replay、C10 disabled、每個 additive shaping、actual/reference 分離、
reward residual、參數凍結與 terminal／discounted tail。這些測試不啟動訓練。

已確認契約不能直接推出 actor 是否比較好，或 critic／reward 取捨誰是主因。
那些結論需依共同 routing 與固定參數的配對 rollout、同 snapshot 的 first-action
分支 rollout 及來源分群統計判斷。不得把這份 contract audit 當成實測因果結論。
