# height_feasible_antisat：Legacy A 的獨立高度控制比較

本版本保留原 A 的 TD3＋Safe-DDQN、raw heading、正式 10,000／10,000／10,000 movement-step 啟動門檻、500 秒 episode、1 秒 movement、0.25 秒 routing、20 秒重分配、gs_reachable 與 guard。環境 reward、delay cost、Dinkelbach／dual、learning rate、policy delay、target noise、Gaussian 排程、replay、batch、感測與傳輸規則均沿用 A。

`movement_control_variant=legacy` 是預設。新版本僅接受 `height_feasible_antisat` 所限定的 A 組合；正式使用時不得改成 D 或 episode_rate_global。

## Policy parameter、command、實際位移

每個 UAV 仍有 3 個 tanh 輸出，joint action 仍為 48 維。speed／heading 物理定義維持原樣。令當下真高度為 z、該 UAV 真 bounds 為 z_min/z_max、decoder 最大垂直速度 Vz=2m/s、movement command 持有 dt=1 秒：

```text
v_low  = max(-Vz, (z_min-z)/dt)
v_high = min( Vz, (z_max-z)/dt)
v_z = v_low + (a_z+1)/2 * (v_high-v_low)
command_z = v_z/Vz
```

上界 raw[-1,1] 對應[-2,0]m/s，下界對應[0,2]m/s；離邊界至少2m時為[-2,2]m/s。raw0在高度上／下界會分別產生−1／+1m/s，並非中性 hover。因此本版本改變近邊界控制與物理探索分布，不是與舊 A 軌跡等價的重構；也未宣稱根治飽和，因為邊界 hover 仍對應 tanh 端點。

只對 true policy-owned active UAV 映射。Search／Hover 保留既有控制及中性 command。每個 movement decision 映射一次，四個 routing substeps 持有同一 command，環境最後的高度與 gateway 限制保留。

三條路徑明確區分：

- Behavior／warmup：原 raw actor 或原 uniform RNG → 原 noise/domain/role → 高度映射一次 → command → 環境。
- Actor loss：actor raw → 原 domain/role → current state 的可微高度映射 → Q1。
- Target：target raw＋原 smoothing → 原 domain/role → next state 的高度映射 → target critics。
- Replay：存已映射 command，sampled action 直接進 critic，不能再套高度映射。實際位移僅為診斷值。

高度映射不是 idempotent。既有 command canonicalization 仍只做 domain／role 處理；Critic.forward 不做新的 policy-to-command 映射。環境的真高度以 float64 持有，state 的 normalized 高度是 float32；相同 z 輸入的 Numpy／Torch parity 與從 state 復算真高度的量化誤差分開驗證，不宣稱兩者 bit-exact。

## Pre-tanh 抗飽和

同一次 actor forward 同時取得 tanh output 與 pre-tanh logits，不改 legacy 的一般回傳介面或參數名稱。只有 active UAV 的垂直 logit 進入：

```text
L_sat = sum(mask * relu(abs(logit_z)-logit_limit)^2) / max(1,sum(mask))
L_actor = -mean(Q1(state,feasible_command)) + antisat_beta * L_sat
```

明示比較起點為 logit_limit=3.0、antisat_beta=0.001，沒有使用 validation 挑選。這是 actor loss 正則，沒有加入環境 reward／critic reward label，也不作用於水平或 Search／Hover。mask 全零時為零；原 actor gradient clipping 保留。actor 最佳化目標增加正則取捨，不能宣稱整個最佳化目標與舊 A 完全相同。

人工測試以 logit20 構造 float32 tanh=1、tanh 導數0及 Q 分支梯度0，此時 L_sat=289、加權=.289，實際 Adam step 仍可降低 active 垂直 bias，inactive bias 不變。單一步後 tanh 可能仍為1；此結果證明梯度與 optimizer 契約，並不代表已解除飽和或改善 EE。

## Checkpoint 契約

新控制與 actor loss 各參數存入明確 metadata／training state；網路維度相同不代表語意相容。新版從頭建立獨立 run。跨 variant 的 model/full resume 明確拒絕；舊 A 缺新欄位時按 legacy 解讀，不能破壞其原有載入／續訓相容性。model checkpoint 只證明 weights／契約載入；full checkpoint 另含 optimizer、replay、RNG 及更新計數。

舊 `movement_diagnosis_runner.DiagnosisController` 的候選 Q／snapshot 流程尚未適配非 idempotent 高度映射，故新版會明確拒絕該入口，避免靜默錯評。原 Legacy A 仍可照常使用；普通 evaluation 及本輪 runtime／transition observer 工程入口不受此限制。

正式預設新增輸出只有每 episode 固定大小的摘要，包括 Q actor loss、L_sat、加權及總 loss、active 垂直 logit／raw 飽和率、梯度 norm 與 command／實際升降摘要。不新增逐秒 reward、逐封包或完整梯度 tensor 檔案。

## 工程驗證與效能比較

工程入口為 `diagnostics/run_height_feasible_engineering.py`，只准用既有隔離 CPU launcher。工程保持完整500秒及原 batch64、movement replay50000、routing replay200000；僅將 critic／actor／behavior 門檻設為64／128／128、mode=smoke，以在單回合觸發真實更新。這不是正式 A 的學習效果比較。

工程記錄原 TRAIN manifest 第一個場景與 source prefix 逐值一致；checkpoint、manifest、resolved config 原檔唯讀。callback 只做串流計數、hash及最多3個 mapping witness，不輸出500筆 step 明細。新 run 的完整 checkpoint 用於實際 model/full roundtrip，沒有複製原 A training replay。

完整500秒已通過：500個movement intervals、2000 routing slots、437次critic更新、186次actor更新，實際新run的model/full checkpoint、optimizer、replay與RNG roundtrip均通過。受影響suite110/110，以及後續inventory輔助的針對性5/5通過；原A ep200完整500秒全部既有trace欄位逐值回歸通過。詳見 `results/height_feasible_antisat_engineering/20261210_v1/report_zh_TW.md` 與原始JSON。工程可貼：

```powershell
Set-Location -LiteralPath 'C:\Users\admin\Desktop\112503003\UAV_HRL'
.\diagnostics\run_height_feasible_engineering.ps1
```

腳本使用已驗證CPU runtime，建立新的UTC結果目錄，保護來源hash，不覆寫既有結果。正式訓練下列指令僅交付、**本次未執行**；設定已經parser＋factory核對，explicit A，沿用原1500場景manifest及正式三門檻10000：

```powershell
Set-Location -LiteralPath 'C:\Users\admin\Desktop\112503003\UAV_HRL'
conda activate 'C:\Users\admin\Desktop\112503003\envs\uav_hrl'
python -u -X utf8 .\run_experiment.py td3_dinkelbach `
    --episodes 1500 `
    --episode-seconds 500 `
    --seed 20260817 `
    --checkpoint-interval 50 `
    --movement-ablation A `
    --movement-control-variant height_feasible_antisat `
    --movement-antisat-logit-limit 3.0 `
    --movement-antisat-beta 0.001 `
    --task-reassignment-trigger-mode new_roi_periodic `
    --task-reassignment-interval-seconds 20 `
    --routing-mode gs_reachable `
    --mutual-next-hop-guard on `
    --td3-delay-cost on `
    --td3-delay-cost-scale-packets 10 `
    --td3-delay-cost-eta 0.05 `
    --training-manifest 'C:\Users\admin\Desktop\112503003\results\periodic_20s\td3_dinkelbach\run-seed20260817-7fbf264-20261208T142204737628Z-8fcc0686\scenario_manifest.json' `
    --output-root 'C:\Users\admin\Desktop\112503003\results\height_feasible_antisat\A'
```

相同命令也保存在 `diagnostics/train_height_feasible_A.ps1`。預設不啟用逐秒reward、逐封包及無界診斷輸出。新版raw0於邊界的內移偏置、uniform暖身的物理分布及近界substep到界時序均可能改變；這些是比較因素的效果，不應稱暖身軌跡與原A相同。驗收結論為「程式與梯度契約通過；正式訓練效能尚待比較」。
