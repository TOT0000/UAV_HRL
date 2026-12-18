# Legacy A ep200 高度邊界診斷：事前契約

日期：2026-12-10（Asia/Taipei）。本檔記錄本輪使用者要求及尚未看候選結果前的選樣、判讀規則；不改正式訓練設定，不啟動訓練。沿用 diagnosing-bugs 的固定條件比較。

## 來源與保護

- 唯一主要來源為原 Legacy A `results/periodic_20s/td3_dinkelbach/run-seed20260817-7fbf264-20261208T142204737628Z-8fcc0686/checkpoints/models/ep_0200`，核對 metadata，非以目錄推定。使用配套 frozen router。
- 預期 raw heading、critic/actor/behavior 10,000 movement steps、legacy reward、gs_reachable/guard on、原 500 秒與空隊列預選/held action/同 slot 多 hop；實際核對後記錄。
- 解釋 Q 使用最後 critic update 所屬 episode 的 USED lambda_EE、movement mu、routing lambda_cost；使用既有經驗證復算，保存 used/after、來源及假設，無法精確還原須標明。
- 隔離 CPU runtime/launcher，不觸發 CUDA，不啟動 optimizer、探索、dual 或任何學習。原 checkpoint 及受保護程式前後 SHA256。不得修改正在執行的 A、GPU 環境、reward、水平控制、探索、重分配與 routing 規則。不使用 episode_rate_global 結果代替 Legacy A。
- 起始可用空間約 131.47 GiB；預估診斷上限 8 GiB（完整 compressed snapshots、精簡每步狀態、無逐封包明細），執行時追蹤。獨立結果 `results/altitude_boundary_diagnosis/20261210_v1`。不自動刪檔、不複製訓練 replay、不常駐所有 snapshot。

## 事前選樣

- 優先既有 source scenes `[0,1,2,3,4,6]`。每場景完整 500 秒 deterministic actor 軌跡，以 decision time `[0,125),[125,250),[250,375),[375,500)` 四層，每層最多一個合格 snapshot，固定 sampling seed `2026121017`；排序合格時間後用獨立 NumPy Generator 固定抽取，不能消耗環境 RNG。
- 合格：真 movement boundary；至少一架當下 policy-owned、實際由 actor 控制的 UAV；已在實際 z_min/z_max 既有容差內；deterministic actor 垂直指令朝外。Search/Hover 排除，不能把近邊界當已到邊界。選樣容差依既有分析 1e-5 m，核對物理 clipping 與事件容差並明確分別記錄。
- 同 state 多合格 UAV，以最小 UAV ID 選一主要介入，不依候選結果。上/下界、role、原輸出與飽和分開記錄。不跨層補額、不放寬、不重複來湊 24。若既有 source 的參數/語意不同，必須產生本輪完整來源軌跡再選樣。
- 最多 24 snapshots；任何 target-policy 敏感度子集固定為各 scene 最早選中時間各一個、最多 6 個，不看結果選樣。共同 noise seeds 預定為 `2026121019,2026121020`，sigma/clip 沿用原模型。只有主要結果方向一致才考慮執行，不與主要母體混算。此細節在候選執行前固定，以保留六場景涵蓋。

## 候選及完整 rollout

- A 原 deterministic actor；B 垂直 0 m/s；C 朝內 0.5 m/s；D 朝內 1.0 m/s。僅選定 UAV 垂直 raw 座標改變，其餘 joint command 不變。上界向下、下界向上，依原 decoder/實際速度限制換算，不假設 raw 全零就是 hover。若速度超合法範圍，事前規則為該候選標記不可行並跳過，絕不更動其他軸。
- 保存 raw tanh、proposed、經原 domain/role mask 後 critic command、decoded velocity、實際位移及能量。Q 直接使用原 Critic.forward 編碼入口，不重複 sin/cos、不以 displacement 替代 command。
- 每個分支相同完整 snapshot、RNG：只第一個 1 秒用候選，之後同 frozen online actor/router，直到 500 秒真 done。不持續強迫向內、不短 horizon、不用 critic 尾值。先驗證 baseline replay 全部物理、reward 與 RNG 和來源一致。
- 外生 RNG 明確獨立並記錄每步 RNG 契約/消耗摘要，介入不能因呼叫次數不同換場景。內生 packet/assignment 路徑可因政策而變，但不能與外生 scenario 改變混淆。

## Q、梯度、執行及指標

- 首步前同 state 查 Q1/Q2/min，主要 Q1；讀取 dQ1/d selected raw vertical、tanh derivative、經原 actor-loss projection/mask 後該座標梯度及相關 actor 參數梯度摘要，無 optimizer step。Q1 對 raw vertical 曲線固定其他座標；真 return 只標實際 rollout 點。
- 保存完整 tail reward 及所有啟用分項：Complete B、energy、C9、COM、delay、C10 與其餘實際項。Q 比 tail return（不加 prefix）。整集 EE 用 prefix+tail B/E，DVP 用原始 V/N（不倒推四捨五入 DVP），保存 tail/prefix/episode 與感測品質/有效性、可得 COM/上傳/回程指標。
- 記錄第一步及後續高度/位移/能耗、多久回邊界、是否恢復向外。原朝外 vs zero 要核對真實位移/能耗/後續物理等價，不能預設等價；若等價仍 Q 不同，另列 alias 證據。
- 非零梯度不代表足以改變行為；遠處較高 Q 不代表局部梯度指向它；tanh 飽和不等於已證明唯一根因。
- 主要 deterministic online continuation 不等於 TD3 lagged target actor + 原 target smoothing 或歷史共同學習分布；單次軌跡非精確期望 Q。敏感度最多 6 個事前 snapshots，使用原 sigma/clip 與共同 noise seeds，另列。

## 判讀與交付

- reward 比較為主要排序：向內實測較高而 Q1 偏原動作，支持 critic 未辨識；向內 reward/Q1 均較高但 actor 朝外，支持 actor 未產生 critic 偏好候選（不宣稱 optimizer bug）；EE 上升但 reward 下降，定位分項為取捨；近同分低辨識度；單步向內未改善只限本介入，不能推論無邊界陷阱。
- 預定 reward tie tolerance `max(1e-6, 1e-8*max(abs(Ra),abs(Rb)))`；Q tie `max(1e-6,1e-6*max(abs(Qa),abs(Qb)))`，同時報實際差距避免硬閾值主導。EE tie 1e-9 Mbit/J。這些是浮點辨識界線，非實務改善門檻。
- 每速度相對 baseline 配對差、每 scene、上下界/role/saturation、Q1 偏好符合率、top1/selection regret/真差距、五類判讀來源。scene 為 cluster，探索 CI 用固定 seed 2026121018 重抽 6 場景，不能當 24 獨立場景；同時報各 scene 與樣本不足。
- 圖：Q1 與真 tail return、reward 分項差、代表高度軌跡、Q1 垂直曲線/梯度。代表 state 使用每 scene 最早選中時間，不挑最佳收益。
- 精簡 CSV/JSON、manifest/原始索引、checkpoint hash/版本環境、修改清單、測試結果與可貼 PowerShell 指令。繁體中文報告明分已確認/仍待驗證；最後直接回答較支持 critic、actor、reward 取捨、局部無改善或證據不足，以及下一個最小驗證。
