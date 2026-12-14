# v42：恢復空隊列預選能力的比較契約

本輪先驗證傳輸機制，再比較整個版本；不把成本守恆或工程測試當成學習改善。結果目錄為 `../results/episode_rate_preselection_pilot/20261209_v1`，與原 A／D、v41 工程結果分開。原 GPU 環境不變，所有實際計算經既有隔離 CPU runtime／launcher。

## 實作界線

`HRL_task_aware._run_routing_slot` 移除僅對 episode-rate 生效的「沒有 HOL 就把 mask 改為 self-only」區塊。兩種模式都使用原 `PacketEngine.get_policy_action_masks`、原選擇順序與互選限制，再呼叫同一個 `serve_event_driven_slot`。引擎、合法性、receiver lock、partial transmission、容量分配、事件時鐘均未為此輪修改。

空 sender 可選擇當時合法的 forwarding receiver，該選擇在 .25 秒 slot 內持有。後續真實生成／接收的封包可依原規則使用它，relay 可在同 slot 收到後繼續轉送。原本沒有合法 forwarding 的情況仍 forced WAIT；沒有捏造 packet、hop 或 payload。控制動作與 packet-routing 歸因分開：空隊列有真實控制選擇，不代表當時已存在可歸因的 HOL。

新模式仍暫存 slot transition，到下一個真實 decision boundary 才填入 successor state／mask。物理服務不依 replay 的便利性改寫。各 sender 可共享同一系統成本作團隊訊號；ledger 每 slot 只 advance 一次，系統核帳不乘 sender 數量。

`RoutingExecutionSummary` 是明確啟用的唯讀 observer，只保留 scalar counters 與每架 UAV 的當 slot 初始空隊列旗標。正傳輸的 UAV 統計只接受 `U2U`／`U2G`，避免把相同整數 sender ID 的 `S2U` 誤認為 UAV 轉送。正式預設無此 observer，詳細逐封包輸出保持關閉。

## 成本與相容性

保留 `c_k=ΔD_k−.05*true_terminal`（整集 N=0 時為0），四 slot 聚合 movement 的 `C_t`。movement 為 `F_move−mu*K_move*C_t`；routing 分別學原非 delay `Qr` 與 signed `K_route*c_k` 的 `Qc`，決策為 `Qr−lambda_cost*Qc`。兩層 gamma=1，只有原500秒終點 done，replay 用更新時的同組參數重計 reward 與 current／next context。準時與晚到的完整 useful delivery 都保留在原收益內。

控制契約 `legacy-preselection-held-slot-v1` 與 schema42 必須同時存在。movement／routing 維度仍623／147，context／replay schema v2不變。舊 v41 強制 WAIT 的 model 與 full-resume 入口皆拒載；本輪不提供 weights-only migration，不能因 tensor 維度相同就稱為相容續訓。Legacy schema40與619／143維保持原契約。

一般正式 CLI 的 fresh／resume 都拒絕以未校準或工程來源繞過 guard。探索性 pilot 只能走獨立明確接受尺度的入口，最多40回合／20,000 movement steps；自己的完整 optimizer／replay／RNG 狀態可在同一總預算內續跑。

## 實驗與判讀

共同命令物理驗證先於任何效能對照，固定 seed2026120916，兩模式各完整0→500秒、不查詢網路、不學習。檢查全部 ordered event/state/slot streams 的 SHA256，不放寬事件容差。實際結果與案例見結果目錄 `physics_equivalence/report_zh_TW.md`。

訓練從頭建立，單 training seed20260817，配對使用原 D 前40回合共同 manifest。兩組 movement 都用 D：sin/cos、critic門檻2,000、actor及行為門檻10,000。保留 policy delay2，因此 actor 梯度實際第一次更新由 critic 更新次數奇偶決定，應以 lifecycle 原始記錄確認，不能只用回合數猜測。ep20尚未actor控制；ep21起actor加原探索噪聲。routing 的 legacy packet replay 與新 dense slot replay 仍各依原版本運作，不能把相同門檻數字視為完全相同的更新時間。

兩組使用原 factory 與 named seed，但輸入維度不同，不聲稱初始網路權重逐元素相同。既有 Dinkelbach 每50回合更新一次；本輪40回合內 lambda_EE仍為初值0，不能稱為完整比率目標已收斂。

保留場景為另外固定 seed2026120917 的三集（num_GT6／5／7），不參與尺度選取與訓練。預定ep20／30／40用凍結 deterministic actor與greedy router評估，每集500秒，關閉探索、optimizer與dual更新，核對模型雜湊和外生 RNG streams。ep20的未訓練 deterministic actor不是暖身 Random policy。

主效能比較 EE、B、E、每回合V/N及其等權平均、原始V/N與VS品質；`ΣV/ΣN`另列，不與回合等權目標混用。跨版本 native reward、Q誤差或 selection-regret 的絕對值不直接比較；共同固定參考 reward另依plan規則重計。

訓練已啟動的唯讀 observer記錄的是 domain-projected deterministic actor 飽和，不能改稱 raw actor。後續固定驗證另外保存真正 tanh raw actor與實際command飽和，尤其heading的+1可能繞回−1。淨水平速度減損比例僅為執行差異proxy，不能獨自當成純場域邊界命中率。

Q1排序僅在ep40的一個保留場景、預先指定t=50／250的兩個狀態比較actor與固定uniform候選；共同prefix後每條tail跑到真500秒。外生串流必須完全一致。這不是全體狀態的精度估計，且deterministic continuation仍與訓練target smoothing／共同學習分布有差別。另對最多256筆原replay做唯讀Bellman誤差診斷，不把in-sample TD loss當成Q真值或排序改善。

新模式同時包含成本定義、狀態context、routing gamma／時間軸與dual起始尺度差異。單seed短程結果只能描述本次版本對照，無法單獨歸因某一因素，也不證明長期收斂或演算法優越。尺度來源與有效係數見 [探索性尺度契約](episode_rate_preselection_pilot_scale.md)；可貼入PowerShell的完整步驟見結果目錄 `execution_commands.md`。
