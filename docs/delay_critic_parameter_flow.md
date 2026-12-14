# Delay／critic 參數資料流與受控實驗可行性

本文件是 2026-12-09 的只讀程式／checkpoint 稽核與實驗設計，沒有修改 HRL、TD3、reward 或正式預設，也沒有執行訓練更新。另存的 [checkpoint inventory](delay_critic_checkpoint_inventory.json) 與 [prefix V/N 核帳](delay_critic_prefix_count_audit.json) 保存機器可讀證據。

已確認的主要限制：

1. 現有 movement observation 不含 lambda 或 mu；replay 用當次參數重新計分，但 current／target Q 沒有參數條件輸入。
2. A ep200 的 full-resume checkpoint 已不存在；D ep200 有完整資料，但保存了 CUDA RNG generator。CPU-only 本輪不能宣稱雙組都從 ep200 精確續訓 20 集。
3. 既有 v6 own-routing source／candidate 軌跡可重用於固定政策 MC critic refit，但它是離線、fresh optimizer 的受控擬合，不是原 TD3 的精確續訓。
4. 240 個 candidates 中有 **113 個的全 episode N 不同於 source 全 episode N**。若採 episode-ratio delay，不能借用同一 source 分母或忽略 prefix V。

## 現有 observation、replay、reward 與 target

| 項目 | 已確認實作 |
|---|---|
| Movement state | schema 8、619 維：16×17 UAV 特徵、8×11 SR 特徵、16×16 coverage、3 個 globals。含 geometry、energy、backlog、角色、coverage、remaining_time；沒有 lambda、mu、累積 V／N，也沒有直接 HOL age/slack。 |
| Actor 輸入／輸出 | 619 維 state → 48 維原始 speed／heading／vertical。 |
| A critic | state 619 + raw action 48，first weight shape 256×667。 |
| D critic | state 619 + encoded action 64，first weight shape 256×683。仍接收原始 48 維 action，由 `Critic.forward` 內部共用 encoder 轉換，不能預先編成 64 維後再重複編碼。 |
| Replay 基本欄位 | state／next_state float32、projected policy-command action float32、current／next movement masks bool、mask-valid bool、not_done float32。Replay action 不以實際邊界截斷後的 physical motion 取代。 |
| Reward 原始量 | B／E、C9／C10／COM raw costs float32；deadline eligible N、first-time violated V 為 int32。 |
| Replay auxiliary | 訓練建構時 `record_auxiliary=not evaluation`。D full200 實際含 episode/scenario/global transition IDs、historical `dinkelbach_lambda` float64，以及 current／next queue、HOL deadline、task、geometry、link 等旁側資料。**存有資料不代表目前 critic 使用它們**；mu 不在此 auxiliary schema。 |

依據：`movement_feature_schema.py`、`centralized_movement.py:get_global_movement_state`／`movement_state_feature_schema`、`utils_update_v2.py:ReplayBufferJoint`、`replay_auxiliary.py`、`td3.py:Critic.forward`。

`ReplayBufferJoint.sample` 先用當次 learner 的 `current_lambda`、`mu_delay` 重建 reward，再回傳 state、action、next_state、reward、not_done 與兩個 masks。它沒有回傳 parameter context、auxiliary、sample indices 或歷史 mu。A/D 的有效計分為：

```text
r_t(lambda, mu) = B_t - lambda * E_t - P_C9,t - P_COM,t - mu * V_t / 10
```

C10 為 disabled、LLM／potential／RND 為零；一般介面仍保留 enable flags／權重，重算時不可誤把 configured C10=1 當 effective C10=1。N 有保存，**但現行 delay deduction 使用 V/scale，不使用 V/N**。重建遵循 replay float32 規則，不直接取已保存的線上 reward 當作未來所有 learner updates 的 label。

現有 TD3 target 是：

```text
a' = project(actor_target(next_state) + clipped_noise, next_mask)
y  = r_t(current_lambda, current_mu)
     + gamma * not_done * min(Q1_target(next_state, a'), Q2_target(next_state, a'))
```

A/D movement gamma=1，原第 500 秒 true terminal 的 `not_done=0`。Actor loss 最大化 Q1；current、target、actor-loss 的 action encoding 都由 critic 共用處理。

`current_lambda`／`mu_delay` 只進 replay reward 重建，沒有送進任何 Q 的輸入；target actor 也不接參數。故目前是「立即 reward 已按當次參數重標籤，target-network 函數本身只能透過權重更新間接追蹤參數」。這不代表固定參數時 unconditioned critic 無法成立；它表示不能以同一個無 context 的函數同時辨識多組參數目標，或把權重尚在追蹤舊參數的 target 值當作已條件化的新參數 Q。

若另做參數條件化 critic，current Q、target Q 必須與 reward 使用同一組 context；actor 可維持原 619 維且凍結，以免把 policy 變更混入 critic-only 對照。新增輸入維度會改 checkpoint 契約，不能把舊 critic／optimizer 直接視為原樣相容。這是另立診斷模型的設計，本輪稽核未更改預設。

## TD error 與 logging 的實際可用性

`td3.py:update_joint` 當下可算出 current Q1／Q2、target Q 及兩個 MSE losses，但 `last_joint_update` 只保留最後一批的 state／next_state、target actor／smoothed actions、noise、actor action、losses、reward、masks、update flags。

它**沒有保存** replay action、sample indices、current Q1／Q2、target Q、逐樣本 TD error、當次 lambda／mu；也沒有由 HRL 將所有 movement learner batches 的這些量持續記錄。因此不能在 optimizer step 後僅靠目前 `last_joint_update` 精確還原原先逐樣本 TD errors：replay action 不在紀錄，且 online／target 權重可能已更新。

新的離線 MC 實驗可直接保存 `prediction-G_MC`，但應稱為 **MC regression residual**，不能稱為 TD error。若另做 TD 對照，需在更新前記錄同批 indices／transition IDs、context、action、Q1/Q2、target Q、not_done、noise 與分項 reward，且不能為了記錄再 sample 第二次，否則會改變 RNG／batch sequence。

## Ep200 checkpoint 與精確 20 集續訓的可行性

以下為本輪實際目錄盤點；full checkpoints 的 retention 為 keep-last=2，未嘗試從未保存的狀態反推舊 optimizer／replay。

| 組別 | Ep200 model-only | Ep200 full | 當時仍存在的 full 目錄 |
|---|---|---|---|
| A | models.pt 9,463,117 bytes；metadata 435,538 bytes | **不存在** | ep0300、ep0350 |
| D | models.pt 9,528,653 bytes；metadata 440,311 bytes | 存在 | ep0200、ep0250 |

兩個 model-only payload 都實際只有 `td3`／`ddqn`：包含 online／target network tensors 與 routing constraint state，沒有 Adam optimizer states、replay、global／named RNG 或 movement training counters。不能把由 model-only 新建的 optimizer／空 replay 稱為 ep200 的精確續訓。

D full200（schema40、`checkpoint_type=full-resume`、episode index199）實際檔案：

| 檔案 | 儲存大小 |
|---|---:|
| training_state.pt | 154,926,610 bytes |
| joint_replay.npz | 234,480,331 bytes |
| routing_replay.npz | 36,222,511 bytes |
| metadata.json | 440,312 bytes |

只讀檢查確認：

- TD3 actor／兩 critic Adam state 均存在，routing reward／cost Adam state 也存在。
- 84 個 network tensors 與 D model-only200 逐項相同。
- Critic updates=98001、actor updates=45000、target critic=49000、target actor=45000；routing reward／cost optimizer 與 target counters 均為99985。
- `next_episode_index=200`、movement transitions=100000、routing slots=400000；movement／routing lifecycle、dual histories、channel lifecycle、packet／SR logging state、training history rows 均存在。
- Joint replay capacity／size=50000、total_added=100000、ptr=0，含148個 arrays，uncompressed NPY members 共844,618,944 bytes；routing replay 23個 arrays，共599,402,944 uncompressed bytes。不能以壓縮檔大小當載入峰值。
- Python、NumPy、Torch CPU RNG 與一份 global CUDA RNG state 存在；named Torch RNG 含 **`td3_target_policy_noise|cuda:0`**。

本次 CPU-only 檢查先設定 `CUDA_VISIBLE_DEVICES=-1`、`PYTORCH_NVML_BASED_CUDA_CHECK=1`，只對信任的本機檔做 `torch.load(map_location="cpu", weights_only=False)` 與 ZIP／NPY header 讀取；沒有建立 agent／optimizer、沒有 restore RNG、沒有呼叫 resume loader、沒有梯度更新。所有讀取的來源檔前後 SHA 相同。

不能把「payload 可用 CPU 安全讀取」等同「可 CPU 原樣精確續訓」：`rng_contract.py:NamedRNGStreams.load_state_dict` 會依保存的 device 建立 generator；此 D checkpoint 需要 cuda:0。官方 `inspect_full_resume_checkpoint` 的 validation 也會走 named RNG 載入，不能因名稱是 inspect 就當作絕對不碰 CUDA。本輪沒有呼叫它以避免重新初始化 CUDA；GPU→CPU 的 RNG 演算法與數值運算也不能聲稱 bit-exact。

因此：A 缺 full200，D 雖有完整 episode-boundary resume 資料，本次 CPU-only 條件下仍未驗證可原樣載入／續訓；A/D 現存 full 的 episode 集合也沒有共同交集。**目前可做的是同一 ep200 network snapshot 的離線 warm-start 對照，不能冒稱雙組均精確續訓20集。** 原 CLI resume 還會 reconciliate 原 run history／狀態，不應直接指向來源 run 做實驗 fork；未來若需 online branch，須先有完整、隔離、可校驗的 run fork。

歷史20集 mu schedule 並未因此遺失：已從 A full350／D full250 的 `mu_delay_used_log` 摘取 **episode201–220** 的實際20值、對應 mu-after／lambda-used、來源 SHA，存入 inventory 的 `historical_parameter_schedule`。A mu-used 由1.1808802884470488至1.3009212047247887；D 由1.9830272594107785至2.1926352054902694。晚期 checkpoint 僅作歷史標籤序列來源，沒有拿它替代 ep200 的起始模型、optimizer 或 replay。

## 可重用 v6 資料的固定政策 MC critic-only 對照

首要方案採直接 supervised empirical suffix returns，不做 bootstrap，以避免把 original TD3 lagged target actor、target smoothing、共同學習／探索 router 與實測 online-actor continuation 的差異混入。

### 不變的條件

- 僅用各組 ep200 **own-routing** `snapshot_source_results.jsonl`／`candidate_results.jsonl` 及其 trajectory、reward JSONL；不混 Test1 共同 A routing 的 policy comparisons，也不混20條 target-smoothed sensitivity trajectories。
- 使用每組固定 online actor、固定配對 greedy router、原 used reference。Movement mu 改作離線 label 時，**router.lambda_cost 保持原值**；不能因兩者數字原先相同就一起改 router，否則既有軌跡不再對應同一 continuation policy。
- State 使用 trajectory `state`，action 使用 `command`（原 replay policy command），不是 `proposed` 或邊界截斷後 `actual`。Current mask 有保存；formal trajectory 未直接存 next mask，若 TD 對照需要，須用 authoritative `movement_mask_from_state(next_state)` 推導並驗證。MC 不需要 next-state bootstrap。
- 原500秒終點保留；每條 candidate 首步後都是同一 frozen actor。其後各 state／actor action 都可作同政策 MC 樣本；末端 true done，不補 critic 尾值。

### 固定資料、分群與三個 fitting seeds

按 source scene 整群切分，該 scene 的所有時間、candidate、actor replay、suffix states 都在同一側。可預註冊 train scenes `[0,2,4,6]`、validation `[1,3]`，A/D 使用同一 scene 分割；或另做 leave-one-scene-out，不能看結果後調整分割。

Source actor 軌跡與各 actor-candidate suffix 是精確重複；需去重，或明確預註冊權重，避免晚期 actor states 被重複放大。四個 random first-action branches 的後續 actor states 是合法資料；但不同 tail 會重疊／相依，不能把它們當獨立場景。去除 actor-replay 重複後，每組約為 source3000＋random tails25200=28200 rows，而真正 random 首步只有96 rows；若做 first-action oversampling，比例須先固定且所有 arms 相同。

三個 fitting seeds 只控制新 optimizer 的 minibatch sequence／必要初始化，不冒充三個原政策訓練 seeds。將 row IDs、scene split、batch indices、update budget、mu block sequence、global scale 及程式 SHA 固定於 experiment manifest。各 arm 使用同 seed 的完全相同 batch indices。這是離線 updates／label blocks；例如20個mu blocks×500 updates=10000 updates，**不是新增20個 environment episodes**。

### 每次 learner update 的 MC label

令 learner update u 的當次 mu 為 mu(u)，固定 lambda=lambda0。對每個起點 t，整個 suffix 都用同一組參數重算：

```text
G_t(u) = sum_{j=t}^{499} [B_j - lambda0*E_j - P_j - mu(u)*V_j/scale]
```

不能把20集mu序列沿某一條 suffix 的未來 movement steps 混加；那代表另一個 future-parameter process，現有 state 沒有條件化該過程。原 anchor 參數、c=1 的 label 應與既有 `empirical_discounted_return`／float32 replay reconstruction 對帳；新參數應從 raw B/E/V/geometry 重建，不把已乘 mu0 的 delay term 直接當 raw V。

受控 arms 可以是固定 mu、歷史20-block mu（lambda固定）、global all-reward scaling、math contract 明確定義的 ratio-consistent delay。每個 arm 都要對其自己明確的目標計 MC residual／Q1同狀態排序，不直接比較不同尺度的原始 MSE。

Global c>0 scaling 必須乘**完整** reward 的所有項；若要求相同初始 value 語意，`Critic.l5.weight` 與 bias 同乘 c，先驗證 Q_scaled/c 與原 Q 相符。評分需解除 c 或報 normalized error；正比例縮放不改同狀態候選的理想排序。這仍是優化參數化的介入，不是無效果的數學替換。

若不把 mu 作 critic context，固定 vs changing-label 實驗只能測 refit／label tracking；不能宣稱已驗證參數條件化修正。若另有 conditioned critic arm，需明列新 schema、初始權重擴充／fresh optimizer 規則，並與相同資料／schedule 的 unconditioned arm 配對，不可偷換成 actor 或 routing 訓練。

## Prefix V/N 與 episode-ratio 的必要核帳

本輪已只讀逐項核對全部240 candidates：

```text
N_episode(candidate) = N_source_before_branch + N_candidate_suffix
V_episode(candidate) = V_source_before_branch + V_candidate_suffix
```

240/240 都精確相符、0 issues；**113/240 的 candidate N_episode 不等於 source N_episode**。證據在 `delay_critic_prefix_count_audit.json`。不可替所有 candidates 借同一條 source 的總 N。

若在 candidate suffix 的中間 t 再取一個 MC 樣本，history prefix 還要包括：

```text
prefix_before_t = source[0:branch_time] + candidate[branch_time:t]
```

不能只有 source 的初始 branch prefix。B/E 的 additive prefix 在同一 snapshot 比較時是共同常數；但 episode-ratio delay 不是同樣情況：

```text
full_DVP = (V_prefix + V_suffix) / (N_prefix + N_suffix)
```

即使 V_prefix 相同，未來 N_episode 可能因 first action 改變，因此 `V_prefix/N_episode` **不是候選間的共同常數**。只用 `V_suffix/N_episode` 可能改變完整 DVP 的候選排序；只除以 N_suffix 更不是整集 DVP。

兩種設計必須分清：

- 固定、事先宣告的 N_ref 下的 additive `(V_t - p_target*N_t)/N_ref`：suffix 可逐步相加，與「每條 trajectory 的全 episode 分母」不同。是否採用由數學 contract 決定，不能自行混稱。
- 以每條 trajectory 的 N_episode 定義 terminal ratio：MC 可用完整觀測結果算樣本，但分母依賴未來，還要帶 prefix counters／完整history。現有619維 state沒有累積 V/N，不能直接宣稱這是同一個 Markov additive Bellman critic。若以相對 prefix DVP 作增量，也須明定 N_prefix=0 的處理。

本文件沒有替數學 contract 擅定新 reward；ratio variant 是明確的目標變體，不應混進 mu-conditioning 或 global-scaling arm。

## 可以與不能推出的結論

- Held-out scene 的 MC error／Q1 ranking 改善，支持「這組固定 continuation／label 下，現有 critic 可被 refit 改善」；MC 不含 bootstrap，不能直接證明 TD3 bootstrap／target lag 已修好。
- 同一 scene 的多個 snapshots、候選與重疊 suffix 相依；場景分群後再配對 fitting seeds，不能當作大量獨立樣本。若只有2個validation scenes，應報清楚樣本限制。
- 單一 channel realization 的 Monte Carlo returns 是樣本，不是已知無噪聲真 Q。固定 actor／router 的分布也不等同原來共同學習／探索的訓練分布。
- Actor 和 router 都凍結、沒有新 rollout 時，EE／DVP 行為不會因 critic-only fitting 而改變；不能把預測／排序改善畫成已實現的 EE 訓練提升。
- 若改參數後 label 變動、而 observation 不包含參數，這是可測的非平穩性假說，不是單靠讀程式就已證實它造成全部 EE 落差。

本文件與兩個新 audit JSON 之外，未更動原始 checkpoint、原 run、正式 v6 raw data 或正式預設。
