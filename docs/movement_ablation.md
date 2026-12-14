# Movement critic encoding 與學習啟動時序的 2×2 對照

這組實驗只比較 critic 的角度表示與 critic 提早學習兩個因素。
actor 輸出、48 維 replay action、實際動作解碼、reward、任務分配及 routing
學習規則共用原本的實作。診斷旗標只記錄觀測，不修正 routing 成本歸因。

## 四組正式設定

| 組別 | Critic action encoding | Critic 開始步數 | Actor 開始步數 | Actor 行為接管步數 |
| --- | --- | ---: | ---: | ---: |
| A | `raw_heading` | 10000 | 10000 | 10000 |
| B | `sin_cos` | 10000 | 10000 | 10000 |
| C | `raw_heading` | 2000 | 10000 | 10000 |
| D | `sin_cos` | 2000 | 10000 | 10000 |

額外新增 E，專門與 D 比較延後 behavior 交接；A–D 的 2×2 設定保持不變。

| 額外組別 | Critic action encoding | Critic 開始步數 | Actor 開始步數 | Actor 行為接管步數 |
| --- | --- | ---: | ---: | ---: |
| E | `sin_cos` | 2000 | 10000 | 20000 |

E 只將 D 的 `movement_behavior_start_steps` 從 10000 改為 20000。
Actor 仍在 10000 步門檻後依原更新節拍學習，不能稱為「actor 延到 20000 步
才訓練」。LR、reward、routing、dual、noise 公式與其他設定都沿用 D。
E 的效果尚待正式訓練與固定場景評估驗證。

A 與 B 隔離角度表示的效果；A 與 C 隔離提早訓練 critic 的效果；
C 與 D 再比較提早訓練後的角度表示效果。四組皆跑相同 1500 episodes、
每集 500 秒、16 UAV、混合 2–8 RoI、seed 20260817，以及每 20 秒的
`new_roi_periodic` 重分配。Actor/critic LR、exploration 與 target noise、
`policy_delay=2`、gamma、Dinkelbach 與 QoS dual 設定都保持原值。
沒有加入動作幅度懲罰、行為混合交接或改動 target smoothing。

`raw_heading` 的 critic action features 維持 48 維；`sin_cos` 將每個 UAV 的
`[speed, heading, vertical]` 轉為
`[speed, sin(pi*heading), cos(pi*heading), vertical]`，共 64 維。
轉換集中在 `Critic.forward`，replay Q、bootstrap target Q 與 actor objective
會走相同的可微轉換。Actor 與 replay 都保留原始 48 維表示。

## 正式訓練指令

以下命令在 `UAV_HRL` 目錄執行。這些是手動啟動指令；文件本身不啟動訓練。
先選定同一份不可變的 1500 集 training manifest，四組直接讀取同一檔案。
此例沿用既有 20 秒版本的 manifest；它必須仍是 train split、1500 集、
manifest seed 20260817。

```powershell
$python = '..\envs\uav_hrl\python.exe'
$trainingManifest = '..\results\periodic_20s\td3_dinkelbach\run-seed20260817-7fbf264-20261208T142204737628Z-8fcc0686\scenario_manifest.json'
$common = @(
    '--episodes', '1500',
    '--episode-seconds', '500',
    '--seed', '20260817',
    '--training-manifest', $trainingManifest,
    '--checkpoint-interval', '50',
    '--routing-mode', 'gs_reachable',
    '--mutual-next-hop-guard', 'on',
    '--task-reassignment-trigger-mode', 'new_roi_periodic',
    '--task-reassignment-interval-seconds', '20',
    '--td3-delay-cost', 'on',
    '--td3-delay-cost-scale-packets', '10',
    '--td3-delay-cost-eta', '0.05',
    '--record-reward-steps',
    '--record-movement-diagnostics',
    '--routing-cost-audit'
)

& $python -X utf8 .\run_experiment.py td3_dinkelbach @common --movement-ablation A --output-root '..\results\movement_ablation\A'
& $python -X utf8 .\run_experiment.py td3_dinkelbach @common --movement-ablation B --output-root '..\results\movement_ablation\B'
& $python -X utf8 .\run_experiment.py td3_dinkelbach @common --movement-ablation C --output-root '..\results\movement_ablation\C'
& $python -X utf8 .\run_experiment.py td3_dinkelbach @common --movement-ablation D --output-root '..\results\movement_ablation\D'
```

每次呼叫仍建立新的 `<output-root>/td3_dinkelbach/run-.../` leaf。
比對四份 `resolved_config.json` 的 training manifest hash、方法與完整設定，
確認只有表中的因素不同。相同 seed 的單次結果是配對診斷；要判斷改善是否
穩定，仍需增加 training seeds，且每個 seed 內維持同一份配對 manifest。

### E：從頭啟動延後 behavior 交接的對照組

以下直接建立 E 的新 run，不讀取 D 的權重、optimizer 或 replay，也不使用
`resume`。訓練場景沿用上方同一份 1500 集 manifest。

```powershell
$python = '..\envs\uav_hrl\python.exe'
$trainingManifest = '..\results\periodic_20s\td3_dinkelbach\run-seed20260817-7fbf264-20261208T142204737628Z-8fcc0686\scenario_manifest.json'
& $python -X utf8 .\run_experiment.py td3_dinkelbach `
    --movement-ablation E --episodes 1500 --episode-seconds 500 --seed 20260817 `
    --training-manifest $trainingManifest --checkpoint-interval 50 `
    --routing-mode gs_reachable --mutual-next-hop-guard on `
    --task-reassignment-trigger-mode new_roi_periodic `
    --task-reassignment-interval-seconds 20 `
    --td3-delay-cost on --td3-delay-cost-scale-packets 10 --td3-delay-cost-eta 0.05 `
    --record-reward-steps --record-movement-diagnostics --routing-cost-audit `
    --output-root '..\results\movement_ablation\E'
```

E 的前 40 集、共 20000 個實際 movement actions 仍是 uniform random。
第 10001 步已開始 actor update；到第 40 集結束，預期 critic 累積 18001 次、
actor 累積 5000 次更新。第 20001 個 action 才首次選用已學習的 actor 加
Gaussian exploration；若當時所有 UAV 被 Search/Hover mask 排除，真正有
active UAV 的接管時間可能更晚，以 lifecycle 兩個 first-control markers 區分。

Movement exploration noise 仍用「已完成步數減 behavior start」的既有公式，
因此 E 的第 20001 個 action 從原本的 noise 起點 0.2 開始衰減；decay 長度
與終點 0.05 不變，target policy noise 也不變。這是延後 behavior 門檻後
同一規則的自然結果，沒有加入另一套 noise schedule。

## 啟動邊界的精確語意

三個門檻都使用全域 joint movement transition 計數，並有不同的檢查時點：
behavior 在選動作前看已完成步數；learner 在本步 transition 存入、計數增加後
檢查門檻。開始門檻不是 episode 編號，也不是只計探索衰減後的步數。

在正式 `batch_size=64`、`policy_delay=2` 下：

| 已完成 movement steps | A/B critic 累積更新 | A/B actor 累積更新 | C/D critic 累積更新 | C/D actor 累積更新 |
| ---: | ---: | ---: | ---: | ---: |
| 1999 | 0 | 0 | 0 | 0 |
| 2000 | 0 | 0 | 1 | 0 |
| 9999 | 0 | 0 | 8000 | 0 |
| 10000 | 1 | 0 | 8001 | 0 |
| 10001 | 2 | 1 | 8002 | 1 |

對 A–D 而言，第 10000 個實際 movement action 仍來自 uniform random；第 10001 個 action
才首次由 actor 加原有 Gaussian exploration 控制。當這個 action 被選取時，
actor 尚未有第一次梯度更新；該步結束才發生表中的第一次 actor update。

C/D 的 critic-only 階段繼續以固定的初始 target actor，加原有 target policy
noise 與 next movement mask，建立 TD3 bootstrap target；它不是在模仿 uniform
random behavior 的老師。每逢原本的 `policy_delay` 更新拍，只 soft-update
兩個 target critics；actor、actor optimizer 與 target actor 均不更新。
Actor 啟用後，依相同全域 critic 更新節拍更新 actor 與全部 targets。
`target_critic_updates` 每更新一對 target critics 計一次。

## 縮時 smoke：只驗證流程

正式門檻是 2000/10000，不是 2/4。以下刻意以 override 縮短成 A/B 的
critic=4、C/D 的 critic=2，actor 與 behavior 都是4，跑單集8秒驗證四條流程。
這保留縮時的2×2結構，但**不是正式時序實驗**，
不能拿其數值當作2000/10000實驗效果。輸出的 preset provenance 會記錄
`smoke` 與覆蓋後的實際設定。

若要用 CPU，在另一個 PowerShell 工作階段執行：

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$python = '..\envs\uav_hrl\python.exe'
foreach ($group in @('A', 'B', 'C', 'D')) {
    $criticStart = if ($group -in @('A', 'B')) { 4 } else { 2 }
    & $python -X utf8 .\run_experiment.py td3_dinkelbach `
        --smoke --episodes 1 --episode-seconds 8 --seed 20260817 --roi-count 4 `
        --movement-ablation $group `
        --movement-critic-start-steps $criticStart `
        --movement-actor-start-steps 4 `
        --movement-behavior-start-steps 4 `
        --task-reassignment-trigger-mode new_roi_periodic `
        --task-reassignment-interval-seconds 20 `
        --record-reward-steps --record-movement-diagnostics --routing-cost-audit `
        --output-root "..\results\movement_ablation_smoke\$group"
}
```

8 秒 smoke 不會到達 20 秒週期邊界；要驗證週期重分配可另外延長 smoke
episode。Smoke 的 batch size、episode horizon 與 checkpoint 行為也不同，
應看實際的 lifecycle first-event markers，不套用正式表格推定更新次數。

## 固定場景評估

現有 `run_experiment.py evaluate` 會從 run/checkpoint 恢復正確的 critic
encoding、routing、20 秒重分配與 frozen dual 狀態，並關閉訓練探索。
此入口以固定 split/manifest-seed/episodes 生成配對 manifest，沒有
`--manifest` 檔案參數。替換 `$run` 成某一組實際的完整 run leaf：

```powershell
$python = '..\envs\uav_hrl\python.exe'
$run = '<替換成完整 run leaf 路徑>'
& $python -X utf8 .\run_experiment.py evaluate $run `
    --checkpoint-episode 50 --episodes 10 --episode-seconds 500 `
    --split validation --manifest-seed 20260817 `
    --record-reward-steps --record-movement-diagnostics --routing-cost-audit
```

四組及所有待比較 checkpoint 使用相同參數，核對輸出
`scenario_manifest.json` 的 content hash。每次 evaluation 仍建立獨立輸出。

若要明確讀取同一份已有的固定 4-RoI test manifest，使用現有 paper evaluator。
此例是 10 集診斷樣本，不是多 seed 的正式論文結論；它沒有 movement/audit
旗標，逐步動作診斷使用上一個入口。

```powershell
& $python -X utf8 .\run_paper_evaluation.py td3_dinkelbach `
    --run-dir $run --suite fixed_roi --roi-count 4 `
    --manifest '..\results\manifests\diag_roi4_seed20260817_10ep.json' `
    --episodes 10 --episode-seconds 500 --checkpoint-episodes 50 100 150 `
    --collect-delay-diagnostics --output-root '..\results\movement_ablation_evaluation'
```

只選已存在的完整 checkpoint。超參數或 checkpoint 的選擇用 validation；
test manifest 留作選擇完成後的比較，避免反覆依 test 結果挑模型。

### E 的固定場景評估

將 `$runE` 替換成新建立的 E run leaf；使用與 D 完全相同的既有固定 manifest、
checkpoint 與評估設定。以下只執行評估，不延續訓練。

```powershell
$python = '..\envs\uav_hrl\python.exe'
$runE = '<替換成 ..\results\movement_ablation\E\td3_dinkelbach\run-... 完整路徑>'
& $python -X utf8 .\run_paper_evaluation.py td3_dinkelbach `
    --run-dir $runE --suite fixed_roi --roi-count 4 `
    --manifest '..\results\manifests\diag_roi4_seed20260817_10ep.json' `
    --episodes 10 --episode-seconds 500 --checkpoint-episodes 50 100 150 `
    --collect-delay-diagnostics --output-root '..\results\movement_ablation_evaluation\E'
```

要取得同一套 movement/audit 診斷，也可將上方 native `evaluate` 指令的
`$run` 換成 `$runE`，保留相同 validation split、manifest seed 與 episodes。
比較 D/E 時，分別呈現總環境步數及 actor 實際控制步數：同為第 50 集模型，
D 已有 15000 個 actor behavior intervals，E 只有 5000 個；兩者不能解讀為
具有相同交接後經驗。模型品質仍需由固定場景結果判斷。

## 診斷與結果解讀

`movement_diagnostics/ep_NNNN.json` 分開記錄 raw actor、加噪聲並投影後的
policy command，以及實際位移反推的 action。只在具有對應資料的母體中
解讀飽和率、角色別統計、方向集中度、FOV capture validity 與
`coverage * clip(I,0,1)`：

- normalized speed `-1` 是 0 m/s，`+1` 是 10 m/s；heading 的兩個端點都朝
  `-x`；vertical 兩端是 -2 與 +2 m/s。各欄位的零點與端點沒有共同物理意義。
- movement mask 關閉 Search/Hover 的 policy control。Search Path Manager
  仍可覆蓋 Search 的速度命令；角色分配與搜尋控制不能算成 actor 的行為。
- 地圖邊界、高度上下界、gateway projection 可能縮短實際位移。因此 replay
  保存的 policy command 不等同實際位移反推的 action，後者不是 replay label。
- Q seam probe 在同一 state/action 只替換同一個 UAV 的 heading，分別比較
  `-1+epsilon` 與 `1-epsilon`，以及 `-epsilon` 與 `epsilon`，物理角差相同。
  輸出為 Q 差的絕對值。週期表示改善連續性，不直接證明 Q 準確、回報改善
  或因果關係；需與固定場景的 complete/timely EE、DVP、感測品質一起看。

`routing_cost_audit/ep_NNNN.json` 記錄 deadline 母體與既有成本歸因的差距，
用來識別 queue 中未被既有 routing decision 成本涵蓋的違規。Audit 不會把
差額補進 replay，也不會改 Safe-DDQN dual；應保留無法歸因的分類。

這個版本不輸出 delay p95/p99；未送達封包若被排除，只對已送達封包計算
百分位會產生 survivor bias。`delay_percentiles=null` 及其原因是明確的輸出
限制，不能讀成尾端延遲沒有惡化。

Raw training reward 仍會隨 lambda/mu 改變尺度。比較組別時同時呈現 complete
與 timely useful goodput、mobility energy、ratio-of-sums EE、system DVP，並
拆開 `B - lambda*E`、geometry penalty 與 weighted deadline cost。個別 episode
或單一 seed 不保證單調改善。

## RNG 與 checkpoint 相容性

配對實驗使用相同 manifest、seed、named RNG streams，以及相同 slot/episode
執行順序。信道每個 routing slot 固定生成所有 potential links 的 latent draws，
不是只對 active links 抽樣；觀測診斷與 seam probe 不消耗訓練隨機流。
這是順序 stream 加 slot cache，不是任意跳過 slot 後仍能還原相同 draw 的
無狀態索引。策略造成的位置、LoS 門檻、range、bandwidth allocation 不同，
實際 fading 分布轉換或 capacity 仍可不同；不能宣稱四組所有鏈路容量相同。

Checkpoint 記錄 encoding、schema、critic action input dimension 與三個
start counters，full resume 也恢復 optimizer、replay、RNG、更新次數與
lifecycle。舊的 raw checkpoint 仍按舊 raw 契約讀取；省略新增設定保留原本
shared warmup 的 fallback。`raw_heading` 與 `sin_cos` 的 critic 第一層尺寸
不同，不能交叉載入權重。改 encoding 或啟動時序應建立新 run，不能借 exact
resume 改成另一組實驗。

## 本次實作驗證

以下皆為CPU短測試；沒有啟動四組1500回合長訓練。

- 針對性測試涵蓋encoding梯度與三條Q路徑、critic-only、checkpoint、
  resume、RNG、封包成本及觀測開關。測試數與結果另存機器可讀報告。
- A組用修改前保存的2回合×6秒結果做逐值比較。開啟兩種診斷後，reward、
  交付量、能耗、movement/routing探索序列及actor/critic更新次數均相同。
- 縮時2×2 CLI各實跑2回合×6秒。A/B用4/4/4，C/D用2/4/4；
  最後critic更新分別9/9/11/11，actor皆4，target critic分別4/4/5/5。
- sin/cos checkpoint經CLI載入、評估成功；原有第50回合raw-heading
  模型也已實際載入CPU評估。兩者的評估凍結檢查均通過。
- 額外30秒、8-RoI的非正式smoke實際跨過20秒定時重分配；系統、
  ledger、生成成本與replay金額的核帳殘差皆為0，無重複terminal成本。

`first_actor_control`是首次選用actor行為來源的事件；若當時所有UAV都
被Search/Hover mask排除，仍會記錄。`first_actor_control_with_active_uav`
另記首次至少一架UAV真正由actor控制的事件。感測統計涵蓋movement
decision boundaries的assigned FOV pairs，不是按生成封包加權的capture統計。

30秒smoke觀測到3241個系統違規；114個符合既有routing-stage統計口徑，
但這114個都在上游首次逾期後才進入routing。因此該短測試沒有
「首次在UAV routing queue違規」的樣本，這個子群比例為null，不是0%。
另有3127個違規封包未產生成本樣本，其中3090個首次逾期時排在SR隊後，
不能誤稱為UAV隊後等待。實際cost optimizer抽到的29列皆為零成本；
這是短測試觀察，不代表長訓練的抽樣分布。

舊第50回合checkpoint只能核對32900個routing-stage違規、2604單位
terminal cost及30296的差額。歷史的first-violation位置、所有cost rows、
optimizer抽樣與可救回的counterfactual沒有完整紀錄；不能把差額當作
已證實「完全沒有成本樣本」或「全部是UAV隊後」。詳見
[routing核帳說明](routing_cost_audit.md)。

驗證及artifacts索引：
`../../results/ablation_implementation_checks/validation_summary.json`。
舊checkpoint核帳：`../../results/routing_cost_audit/legacy_ep50_summary.json`。
擴大執行的部分舊測試對C10、delivery/progress、routing mask、horizon或
ROI fixture仍有過時預期，已以原HEAD程式重現；沒有改動這次應保留的
科學設定來迎合舊測試。4項reward相關重現證據另存
`../../results/ablation_implementation_checks/preexisting_regressions.json`。

目前尚未驗證B/C/D的EE或DVP會優於A。表示連續、時序正確、核帳一致，
都不等同於策略品質已改善。

主要修改位置：

- `td3.py`、`movement_action_encoding.py`：critic編碼與target更新。
- `movement_ablation.py`、`experiment_config.py`、`movement_agents.py`、
  `run_experiment.py`：四組設定、CLI與metadata。
- `HRL_task_aware.py`、`movement_diagnostics.py`：三門檻、lifecycle及動作觀測。
- `training_checkpoint.py`、`paper_evaluation.py`：契約、續跑及評估相容。
- `routing_cost_audit.py`、`run_routing_cost_audit.py`、`Packet_scheduler_v1.py`、
  `routing_transition_ledger.py`、`utils_update_v2.py`、`DDQN.py`：純觀測核帳。
- `tests/test_movement_critic_encoding.py`、`tests/test_movement_ablation_contract.py`、
  `tests/test_movement_ablation_flow.py`、`tests/test_routing_cost_audit.py`：新增驗證。

## E 新增驗證

新增 E 後，CPU 執行下列 15 項 contract/real-loop 測試全部通過：

```powershell
& '..\envs\uav_hrl\python.exe' -X utf8 -m unittest discover -s tests -p 'test_movement_ablation_*.py' -v
```

涵蓋 E CLI 與 metadata、A–D 原設定、D/E 時序不相容時拒絕 resume、
actor 在 random behavior 期間確實改變權重與 optimizer state，以及此階段
存檔續跑後，reward、交付量、能耗、探索紀錄及 lifecycle 與不中斷訓練一致。

另完成 E 的 2 集 × 6 秒 CLI smoke，門檻刻意縮為 critic=2、actor=4、
behavior=8。第一集結束時環境 6 步全為 random，但 actor 已更新 1 次；
第 9 個 action 才改用 actor。12 步結束時 critic/actor/target critic/target actor
累積更新為 11/4/5/4，behavior 為 random 8 次、actor 4 次，routing 核帳殘差皆為 0。
輸出明確標為 smoke、preset overridden，不能作為正式 2000/10000/20000
時序的效能結果。沒有啟動 E 的完整長訓練。

核驗報告與 smoke 路徑見
`../../results/ablation_implementation_checks/E_delayed_behavior/validation_summary.json`。
