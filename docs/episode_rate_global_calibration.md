# episode_rate_global 的 TRAIN 校準

2026-12-09 補充：原 routing 候選敏感度校準仍為 `INSUFFICIENT`，`ready_for_training=false`。v42 恢復 legacy 空隊列預選／held action 的物理服務能力後，另用事先定義、非敏感度校準的探索性尺度進行受限 pilot；詳細來源、公式與 guard 見 [pilot 尺度契約](episode_rate_preselection_pilot_scale.md)。其 `K_route=18325.82485371962` 不得回填至原校準結果，也不得標成 `CALIBRATED`。

此工具只決定固定的尺度與起始步長，不訓練 actor/router，也不把校準通過解讀為 EE、DVP 或 critic 已改善。新模式的完整數學與 checkpoint 契約見 `episode_rate_global.md`。

## 資料及估計量

`diagnostics/calibrate_episode_rate_global.py` 讀取已完成、已通過還原與 replay 核查的 movement diagnosis v6。Movement 使用原本各自的 frozen actor/router/reference，同一 snapshot 的 actor 與四個真實隨機候選比較。只改第一個 movement 動作，之後使用同一 deterministic actor；每個候選跑到真正的 500 秒終點。

每一對計算 `ΔF = F_reference − F_candidate`、`ΔD = V_reference/N_reference − V_candidate/N_candidate`。`F` 是 snapshot 後直到 500 秒的**所有非 delay reward 項之和**；`D` 是包含 snapshot 前 prefix 的**全回合** raw violated/eligible packet ratio。不能把尾段 ratio 當作全回合 ratio，也不能把舊 delay cost 金額當作違規封包數。校準要求最終 `N>0`；`N=0` 的新模式處理方式由正式 ledger/dual 定義，不能在這裡補一個分母。

TRAIN source scene 固定為 `[0,3,6]`，validation 固定為 `[1,2,4]`。每個觀察到的 policy group 都必須包含三個 TRAIN scenes；場景 ID 與 index 必須一對一，避免 split alias。Validation 只在 `K` 決定後描述固定尺度，不選 `K`、門檻或步長。

層級估計順序預先固定為：

1. 每個 snapshot 對其候選的 `|ΔF|`、`|ΔD|` 各取 median。
2. 每個 `(group,source scene)` 對 snapshots 各取 median。
3. 每個 source scene 對 groups 各取 median。
4. 對三個 TRAIN source scenes 各取 median，最後 `K = F_scale / D_scale`。

這是兩個尺度之比，並非 per-pair ratio 的 median。零差值保留，不能只挑有利或非零候選；每個 snapshot、group 和 source scene 都等權。原先的快速 pooled-pair 草算不是採用版本。

`D_scale <= 1e−6` 或 `F_scale <= 1e−8` 時回報 `INSUFFICIENT`，不以 epsilon 製造很大的 `K`。以 source scene 為 cluster 做 4,096 次 paired bootstrap，保存每一次所抽場景、兩個尺度與 K；有效 bootstrap 比例低於 80% 亦判不足。只有三個 TRAIN scenes，區間只描述本次固定 policies/fading 下起始尺度的穩定程度，不能當作泛化改善證據。

## Route 資料必須獨立收集

`diagnostics/collect_routing_rate_calibration.py` 只做 bounded、evaluation-only 真實 routing 候選，不能挪用 movement 的 K。輸入是舊模式保存的 movement snapshot，延續原本 frozen movement actor/router，選定一個實際 routing decision 的接收端作一次替換，再完整跑到 500 秒。Root 的診斷 override hook 在正式合法 mask 檢查前執行，替代動作也必須通過同一 mask/guard。

初始 collection v1 的三個 TRAIN pairs 僅選「有 HOL、至少兩個合法 forwarding」的第一個決策，實際得到三組 `ΔF=ΔD=0`；這批零效果證據保留，不能宣稱校準成功。v2 先以不更改行為的 reference rollout 讀取既有 `serve_event_driven_slot` 的 `active_links` 結果，預先規定選最早出現正傳輸 bits 的合格 slot，再取 sender ID 最小者。候選的選擇不看終點 F/D。接著從同一 snapshot 重跑，在同一 uid/slot、state、mask、先前 sender prefix 上替換一次動作。記錄 reference/alternative 實際第一個 slot 的服務 bits，避免把未執行的 held action 誤當有效干預。

替代規則固定為：若 GS 合法且原策略未選 GS，選 GS；否則選距 GS 最遠的另一合法 forwarding receiver，平手取較小 ID。這不是最佳 route 搜尋器，也不保證 DVP 對單一動作有足夠敏感度。若實測仍不足，必須回報不足，再事先宣告有限的 TRAIN 擴充規則；不能用 validation 選會產生非零結果的 slot。

Route `F_tail_non_delay` 來自每個 slot 的 `total_routing_reward` **系統總額只加一次**。目前 `gs_reachable` 實作包含 timely + late complete useful bits / 10,000；不能將它描述為 timely-only，也不能把同一個 global reward 對 senders 重複加總。Reference 要逐 array 精確 replay 原來源軌跡；pair 外生 RNG digest 相同、checkpoint hash 不變、policy updates 為 0，並保留 CPU runtime 與外部程序 exit 證據。

通用 route JSONL 每行必要欄位如下；同一 state 的 reference/alternative 需相同 continuation、reference parameters、scene 與 snapshot ID：

```json
{
  "schema": "episode-rate-calibration-candidate-v1",
  "layer": "routing", "action_semantics": "routing_choice",
  "group": "A", "source_scene_index": 0, "source_scene_id": "exact-id",
  "snapshot_id": "exact-same-state-id", "candidate_id": "reference",
  "reference_candidate_id": "reference", "continuation_id": "frozen-policy-hash",
  "reference_parameters": {}, "first_action": {"0": 16},
  "F_tail_non_delay": 1.0,
  "whole_episode_violated_packets": 10, "whole_episode_eligible_packets": 100,
  "horizon_seconds": 500, "terminal": true,
  "first_action_only_changed": true, "same_state_verified": true, "policy_updates": 0
}
```

正式 CLI 還要求 JSONL 同目錄的 `plan.json`、`collection_manifest.json`，以及每對的 `pair_result.json`、CPU `runtime_proof.json`、外部 exit/stderr 證據，並核對 JSONL 與已完成 pair records 一致。只有上面的欄位、沒有執行證據的手寫資料不能當作可用訓練校準；純 `calibrate_layer` 函式則可供獨立數學測試。`--route-records` 可同時接多個已完成 collection 的 JSONL。

## 乘子座標與步長

真正進 reward 的係數為 `α = K μ`（routing 對應 `K_route λ_cost`），有效更新步長為 `η_effective = K η`。工具先在 α 座標設定起點與反應尺度，再轉成正式 config 所需的 `multiplier_initial`、`multiplier_eta`，而不是繼承 legacy 數字：

`α_initial = 0.1 K`；`r_ref = max(0.05, median_TRAIN |D_reference−0.05|)`；`η_effective = K / (20 r_ref)`。

因此初始 delay 權重是「median 候選差異平衡單位」的 10%；在 TRAIN 典型殘差大小下，20 次同方向 dual 更新把 α 改變一個 K 單位。10% 與 20 是可重現的起始設計選擇，沒有被證明最優。JSON 明列這些規則與 α 單位；movement/routing 分開計算。

純座標測試 `K→aK` 時須同時 `μ_initial→μ_initial/a`、`η→η/a`。此時每個 signed cost 的 reward、`α_initial`、`η_effective` 及 nonnegative projection 後 α 路徑都不變。只改 K 而不調乘子/步長就不是等價實驗。這個等價式不保證神經網路與 optimizer 在不同 Qc 參數化下數值軌跡相同。

## 執行

在 `UAV_HRL` 目錄，route collector 使用已驗證的隔離 CPU runtime；不更換正式環境套件：

```powershell
python -B -X utf8 diagnostics/collect_routing_rate_calibration.py `
  --formal-dir ../results/movement_diagnosis/formal_20261209_v6 `
  --output-dir ../results/episode_rate_global/route_candidates_NEW `
  --runtime ../results/delay_dual_diagnosis/20261209_v1/cpu_torch_runtime `
  --groups A --scenes 0 3 6 --snapshot-time 50 --workers 3

python -B -X utf8 diagnostics/calibrate_episode_rate_global.py `
  --movement-formal-dir ../results/movement_diagnosis/formal_20261209_v6 `
  --route-records ../results/episode_rate_global/route_candidates_NEW/route_records.jsonl `
  --output-dir ../results/episode_rate_global/calibration_NEW

python -B -X utf8 -m unittest tests.test_episode_rate_calibration -v
```

每次指定全新的輸出資料夾；舊紀錄不覆寫。`calibration.json` 包含 input/implementation SHA256、兩層 `status/K/multiplier_initial/multiplier_eta`、bootstrap、固定 K validation 結果。只有兩層都 `CALIBRATED`，`ready_for_training` 才是 true，可交給 `--episode-rate-calibration-file`。缺少 routing 或 routing 尺度不足時工具仍保留 movement 結果，但不能假裝已提供可用的雙層校準。
