# episode_rate_global：Safe-DDQN 與 checkpoint 契約

這是共用 episode 等權 DVP 目標的比較版本，不是既有 critic 問題的已驗證修復。500 秒／0.25 秒 slot、signed rate cost、routing gamma、state context 及 replay 時間鏈均涉及必要契約變更，結果不能單獨歸因於其中一項。

## 路由模型

`DDQN(..., delay_constraint_mode="episode_rate_global", gamma=1, episode_rate_K_route=K, lambda_cost=initial_lambda, eta_c=eta_route, ...)` 明確啟用。legacy 是預設；沒有為舊模式更換成本定義或 gamma。

新模式保留兩個線性輸出的 Q network。`Q_r` 學既有非 delay 的完整路由收益；`Q_c` 學 `K_route*c_k`，兩者從同一筆完整 slot 範圍取樣，使用相同真正 episode terminal。選擇仍是原合法 mask 內的 `Q_r-lambda_cost*Q_c`。負成本、負 target、負 `Q_c` 均不裁切，也沒有在 `Q_r` 額外扣一次 delay。

標準路由 observation 143 維保留原順序，末尾增加四維：累計 V／固定 count scale、累計 N／固定 count scale、`lambda_cost*K_route`／固定 coefficient scale、已知的 episode 剩餘時間比例。最後一維是有限 horizon 所需的已知時鐘，不是未來 final N。mask 仍取原 prefix。選路與 Q 診斷入口透過共用 context helper更新有效乘子；replay 用原始 int64 pre/post V/N 及 update 當次 lambda 重建 current／next context，保留已知時鐘，避免沿用 collection 乘子。buffer 和 DDQN 的 K／context scales 不一致會明確拒絕。

`lambda_cost`、movement 的 `mu_delay` 是不同 state。新模式 lambda 初值、eta 取當次設定，不沿用 legacy 的固定初值校驗。每個非空 episode 後更新 lambda，不受 optimizer warmup gate 控制；這沿用原有 dual 與 optimizer 分開的啟動關係。N=0 跳過。記錄 K、eta、used／after、有效係數及實際有效更新量。

將 K 乘 a 並將 multiplier 初值及 eta 除 a，可保留有效係數的 rate-residual 更新動態與即時加權成本；這不代表不同尺度下的神經網路 optimizer 學習過程必然逐位元相同。針對性測試覆蓋非空、空母體及投影更新。

具體而言，`alpha=K*lambda_cost` 的更新為 `alpha_next=max(0,alpha+K*eta_route*(DVP-.05))`。如果改以 scaled constraint `g_scaled=K*(DVP-.05)` 解釋對偶梯度，對應的 lambda 學習步長是 `eta_route/K`；固定 eta 卻改 K，並沒有保留相同有效步長。

新模式的 loss history 與可啟用的 training event buffer 上限皆為 128，另外只保留最新 batch 彙總。legacy 的紀錄行為保持原狀。

## Checkpoint

- legacy 寫 schema 40，舊 A／D 沒有新 mode keys 仍視為 legacy，無新增必填欄位。
- 恢復 legacy 空隊列預選與 held-slot 轉送後，新模式寫 schema 42，增加 `routing_control_contract=legacy-preselection-held-slot-v1`。維度仍為 623／147，路由 context 與 replay schema 仍為 v2，兩層 gamma 仍為 1；沒有改動 signed cost 定義。
- 舊 schema 41 的空 HOL 強制 WAIT 模型與 full resume 在讀取權重前明確拒絕，不視為新版相容續訓。雖然維度相同，本輪未提供 weights-only migration；若未來需要，必須另作顯式 warm start，不能聲稱精確續訓。原 v41 工程資料保留。
- schema 42 另存並核對 `episode_rate_scale_provenance`：尺度 source、artifact SHA256 及 pilot 回合上限。一般訓練 CLI 要求 `ready_for_training=true` 且兩層 `CALIBRATED`；手動指定 K 不能繞過。`predefined_experimental` 僅由獨立、顯式接受且有 40 集／20,000 movement steps 上限的 pilot 入口啟用。
- 新 replay archive 保存完整 raw pre/post V/N、signed c、terminal、mode、K；保存與嚴格比對 replay schema／scales、ring ptr／size／total_added，檢查 raw cost 可由累計計數重建。current／next mask 與既有動作格式沿原資料保存。
- 新 full resume 必須有 `episode_rate_global_state={ledger, routing_pending, movement_pending}`。只接受真正 episode 終點、drained pending，並核對 ledger V/N 與 canonical packet counts；缺失或不守恆明確拒絕。optimizers、更新計數與其他既有 RNG／環境契約照原 full resume 流程恢復。
- 模式、K、eta、context schema／尺度、gamma 不相容時拒絕；不提供舊模式 replay 或權重的默默遷移。

## 小規模驗證

新增 `tests/test_episode_rate_ddqn_checkpoint.py`，覆蓋 signed Q target、非 delay reward 無重扣、同 slot／同 context、真正 terminal、K 座標等價、constraint round trip 與模式拒絕、ring／raw counter 保存，以及 full boundary／pending 狀態核查。

在專案目錄以隔離 CPU runtime 執行：

```powershell
..\envs\uav_hrl\python.exe -X utf8 diagnostics\cpu_diagnosis_launcher.py --runtime '..\results\delay_dual_diagnosis\20261209_v1\cpu_torch_runtime' -- tests\test_episode_rate_ddqn_checkpoint.py
```

加入路由時鐘後，原 74 項集中測試通過；再新增實際 factory／model＋full codec roundtrip，合計 75 項。最新結果見 `results/episode_rate_global/ddqn_checkpoint_focused_tests_v3_full_roundtrip.json`。新增 roundtrip 用真正 623／147 維 agent、五個已有 Adam moment 的 optimizer、raw replay 與 2,000-slot ledger fixture，並在恢復 named RNG 後繼續更新，比對 actor／critic／Qc 與更新節奏一致。這個 codec fixture 沒有冒稱為完整環境模擬。

另以既有 A200 scene2、無探索／無更新，實際比較 archived baseline 與最終 current 的完整 500 秒環境：500 筆 raw reward、九組 trajectory array、八項終局指標、參考乘子及 neural tensors 完全一致。證據為 `results/episode_rate_global/legacy_regression/legacy_500_exact_comparison_clock_v2.json`。archive 含原先 14 個來源檔；routing factory 未在原 archive 中，因此兩方共用其未變的 legacy 分支並記錄來源 SHA。這是該固定 evaluation 案例的相容性證據，不代表所有訓練軌跡均已逐位元驗證。

新模式有梯度更新的 500 秒環境 smoke 由其獨立結果另行判定；這裡不將單元測試、codec 或 legacy regression 通過寫成新模式 EE／DVP 改善證據。
