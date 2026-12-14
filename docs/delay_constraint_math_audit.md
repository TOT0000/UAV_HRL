# Delay constraint 的目標與乘子數學稽核

日期：2026-12-09。範圍是目前 TD3 movement 的 H1 假說、封包母體、reward 與
episode dual 公式。本文件只新增稽核與離線實驗規格，**沒有修改正式 reward、
設定、dual、checkpoint 或既有結果**。下列行號以本次稽核版本為準，應同時用
函式名稱定位。

## 結論與仍缺的研究定義

1. 程式確實用 movement reward `−μ·V/10`，但 episode 後用
   `μ ← [μ+η·(V/N−0.05)]₊`。`10` 是成本單位的尺度，不是 episode 的 eligible
   封包數，也不是每秒比例。
2. 若所有 episode 的 N 都是同一個政策無關常數，這兩式可以解釋成同一約束的
   固定縮放與 dual 步長預條件，不能僅因分母不同就判為錯誤。
3. 本系統 N **不是普遍固定或政策無關**：FOV 生成受感測有效性與任務生命週期
   控制，COM 啟動受 mission-assignment 時間控制。即使 N 只是外生隨機變量，
   `E[V/N]` 與 `E[V]/E[N]` 也不同；現行兩式不能普遍視為同一 Lagrangian。
4. 研究目標尚不能由現有文件唯一決定：episode dual 指向平均 episode 比例，
   paper canonical 統計則跨 episode 池化分子分母。找到的是實作與評估契約，
   **沒有找到論文原式／研究規格，明確宣告是哪一種人口加權方式**。
5. 因而 H1 應分成具名假說：`H1-episodic-ratio` 或 `H1-pooled-surplus`。
   前者可作獨立 critic 的首要受控測試，理由是保留目前 dual 的比例語意；
   這不等於認定它就是論文正式目標。後者只在選定 pooled 目標時是相應約束。

還缺的原始研究目標文件至少要明定：

- 是隨機抽一個 episode 後抽封包的 `E[V/N]`，還是從所有 episode 的封包池
  抽一個封包的 `E[V]/E[N]`？是否要求每個場景／每個 task 都符合，或只要求 ALL？
- `DVP≤5%` 是期望約束、每集幾乎必然約束，還是
  `Pr(DVP>5%)≤α` 的 chance constraint？一個 scalar dual 不會自動保證每集均 ≤5%。
- episode 的場景分布、RoI 權重、訓練 seed／外生事件的機率空間，以及 N=0 的定義。
- eligible population 是否就是目前由政策影響的「實際生成」封包，或研究原意是
  政策不能關掉的外加 offered demand；有沒有最低服務量／啟動率要求？
- 5% 對應的論文式號、抽樣母體與期望運算子，及成本 scale／乘子單位的映射。

搜尋了專案根目錄、`docs/`、`EXPERIMENTS.md` 與 evaluation/paper 程式；未見本
專案的 README 或論文 PDF／TeX 原稿。工作區套件 cache 的 PDF/README 不是
本研究目標文件。本文件的數學結論直接由下列公式推導，沒有以外部文獻代替
尚未提供的研究目標。

## 1. 程式已確認的 N、V、reward 與更新

| 位置 | 已確認行為 |
|---|---|
| `experiment_config.py:292–308` | target δ=0.05，movement scale s=10，η=0.05，μ初值0；註解說明 s 為數值成本尺度。 |
| `HRL_task_aware.py:583–680`，`TD3DelayCostState` | 一集內 μ 固定；`update_after_episode` 在648–666以 V/N−δ 更新；N≤0跳過，不把DVP當0。metadata 的 `episode_end_system_ratio_of_sums` 指一集內合併系統計數，不能解讀為跨 episode 的 ratio of expectations。 |
| `HRL_task_aware.py:1878–1917`，`_interval_reward` | 基礎 Dinkelbach reward 減 `μ·deadline_violated_count/s`；沒有 `+μδN/s` 或每集 1/N 正規化。 |
| `utils_update_v2.py:385–449`，`ReplayBufferJoint._reward_numpy` | replay 依當前 λ/μ 重建 reward；437–439扣 raw V/s，並非只在記錄器如此。N雖有保存，這個扣款路徑不使用N。最後轉float32。 |
| `HRL_task_aware.py:5010–5031` | 每個一秒 interval 取 deadline window 的 n_t、v_t，分別累加 episode N/V及 V/s。 |
| `HRL_task_aware.py:5690–5725` | 逐interval N/V與 authoritative system N/V守恆檢查；episode DVP=N>0時才為V/N，否則None。 |
| `HRL_task_aware.py:5750–5757` | training episode結束才呼叫movement dual更新；evaluation凍結。 |
| `Packet_scheduler_v1.py:1123–1255`，`_new_packet` | 生成時 `qos_eligible=True` 即唯一增加task/system分母；不是送達才加入分母。 |
| `Packet_scheduler_v1.py:1267–1314` | 正式FOV及COM封包生成即eligible；COM的S2U尚未完成不會把它排除於系統母體。 |
| `Packet_scheduler_v1.py:1460–1466`，`system_qos_counts` | V=`total_violated`；N=FOV/COM `eligible_packet_counts`之和，非routing-stage母體。 |
| `Packet_scheduler_v1.py:1745–1775`，`deadline_window_qos_counts` | n_t為deadline在(t,t+1]的eligible包；v_t=n_t−該批timely包。不是該秒routing決策數或只計已送達包。 |
| `Packet_scheduler_v1.py:1866–1884`，`_count_violation` | 以`violation_counted`去重；未到routing的違規也計入system V。 |
| `HRL_task_aware.py:3124–3132` | injection cutoff不晚於T−最大task deadline。 |
| `Packet_scheduler_v1.py:5307–5321`，`finalize_episode` | 對尚未完成的正式eligible封包作terminal settlement；系統V不只計已送達包。 |

因此在正式 500 秒、目前 cutoff/settlement 契約下：

```text
N_e = Σ_t n_e,t = 該集正式生成的QoS eligible封包總數
V_e = Σ_t v_e,t = 其中首次未能timely完成的唯一封包數
0 ≤ V_e ≤ N_e
R_e = F_e − μ_e V_e/s,  s=10
μ_(e+1) = [μ_e + η (V_e/N_e−δ)]₊, N_e>0
```

F_e 包含原本 B−λE、C9/COM等既有signed reward，並不只有 EE。本文只隔離 delay
約束；不改其他reward項，也不把幾何分數與成本金額稱為封包數。以下加總推導
假定 γ=1、完整終點及一集內固定μ；若 γ<1，直接折扣 v_t/n_t 不再是同一完整
episode 約束，不能省略這項條件。

### N 為何可能受政策影響

- `Packet_scheduler_v1.py:2903–2956`：FOV generation clock依當前assignment建立，
  sensing無效會移除clock；`3076–3101`又在事件實現時重查assignment與感測有效性。
  UAV movement直接改變這些條件。有效感測時，image quantity也會改packet物理
  大小，但「大小」與「包數N」仍是兩個不同量。
- `Packet_scheduler_v1.py:2958–2994`：COM從SR mission assignment啟動，之後固定
  50Hz，並不以UAV接通/S2U成功作為是否eligible的條件。這能防止「無receiver所以
  COM包不列母體」，但不能保證整個閉迴路下mission啟動時間外生於movement政策。
- 既有 `formal_20261209_v6/episode_results.jsonl` 的同一 scene014（RoI=2），
  A200 N=54,842，D200 N=53,489，三個random N=54,959／54,960／54,960。
  這是已存在、共同外生場景的數據核對，不是新模擬。相同scene seed不代表N固定。

這不表示每一個routing action都能改變N；它表示**不能對所有movement政策假設
N是固定常數**。N的內生性來自原模型，而不是本次稽核新引入。

## 2. 文件中並存的兩種跨集語意

`EXPERIMENTS.md:226–233`明列逐集V/N的dual更新，並定義系統包含pre-routing包；
`docs/movement_diagnosis_contract.md:23–46,70–75`明列 V/s reward及同一dual。
這些是實作契約，沒有寫出跨episode的研究約束究竟是哪一個期望。

另一方面，`EXPERIMENTS.md:872–891`指定paper canonical DVP先跨episode加總
numerator/denominator，再對training seeds等權平均。
`evaluation_aggregation.py:137–158,161–162,208–236`實作：

```text
每個訓練seed的canonical DVP = Σ_e V_e / Σ_e N_e
```

在指定episode分布且有有限期望、E[N]>0的重複抽樣語意下，這個統計量對應
`E[V]/E[N]`。它不是 `E[V/N]`。同一集內的 `V/N` 當然也是該集分子／分母比；
「ratio of sums」這個名稱本身不足以區分聚合層級。近期 movement diagnosis
另外呈現 equal-scene mean與pooled DVP，兩者作為描述統計都可以，但不能互相
代替來宣告哪個訓練constraint已達標。

## 3. 兩種候選研究約束與 Lagrangian

令 π 為政策、ω為外生場景及未來事件，J(π)=E[F]，μ≥0，δ=0.05。
先假設N>0幾乎必然，空母體另見第6節。

### H1-episodic-ratio：每個episode等權的平均DVP

```text
g_E(π) = E[V/N] − δ ≤ 0
L_E(π,ζ) = J(π) − ζ·(E[V/N]−δ), ζ≥0
```

ζ是「每單位機率殘差」的乘子；現有μ是「每s個違規」的乘子，數值不能沒有
映射就當同一單位。若以固定K>0縮放constraint，可等價寫成
`L_E,K=J−μK(E[V/N]−δ)`，ζ=μK。K不改可行集合，但會改乘子／步長尺度。

### H1-pooled-surplus：封包池的平均DVP

```text
g_P(π) = E[V]/E[N] − δ ≤ 0, E[N]>0
h_P(π) = E[V−δN]/s ≤ 0
L_P(π,μ) = J(π) − μ·E[(V−δN)/s]
```

g_P與h_P的**可行集合相同**，因為E[N]>0；但它們的Lagrangian在違規／鬆弛
區域不必有同一梯度或同一更新軌跡。h_P有可加的per-interval sample
`(v_t−δn_t)/s`，不需要假設V與N獨立。

若堅持直接對g_P微分，令q=E[V]/E[N]，則
`∇g_P=(∇E[V]−q∇E[N])/E[N]`。不能在非零殘差時，把q永遠替換成δ並宣稱
兩個Lagrangian逐點完全相同；使用h_P是選擇一個可行集合等價的constraint。

## 4. 哪些情況現行式可用步長解釋

### 全部episode共用同一個政策無關N=n>0

```text
h = (V−δn)/s = (n/s)·(V/n−δ)
L = J − μ·E[V]/s + μδn/s
```

`+μδn/s`對政策為常數，從primal reward省略不改候選排序或policy argmax。
現有更新可寫成

```text
μ ← [μ + (ηs/n)·h]₊
```

因此是同一count-scaled constraint上的固定正步長預條件。這是數學等價的存在
條件，不代表改cost scale卻不映射μ/η時，訓練軌跡仍完全相同或保證收斂。

### N是政策無關、但隨外生場景改變

對pooled目標，`+μδE[N]/s`仍對政策為常數，可在primal中省略；但其正確
sample dual residual是 `(V−δN)/s`。現有 `V/N−δ` 一般不是同一個殘差的
無偏估計。對episodic目標，現行reward中的E[V]/s也不能以單一常數乘子換成
E[V/N]。N外生不代表V與N無關，更不代表N固定。

### N受政策影響

對pooled目標，`+μδE[N]/s`不再是policy常數；省略它會漏掉分母的政策效果。
對episodic目標，既不能省掉1/N，也不能把逐集分母替換成一個隨policy變動的
當集N來冒充固定scale。只調η無法修復primal缺少的N項。

### 為何不能把sample相依η一律叫合法預條件

將**期望殘差算出後**乘一個固定、正的全局常數，或由過去資料決定、對當前
抽樣噪聲獨立的適當步長，是可解釋的尺度／預條件。可是

```text
E[(s/N)·(V−δN)/s] = E[V/N]−δ
```

一般不等於某個固定正常數乘 `E[(V−δN)/s]`。當集N正是當集樣本的一部分；
以它縮放會改變不同場景的權重，連期望更新方向都能反轉。只有額外的固定N或
相應獨立／比例條件成立才可化簡，不能由「η可以調」直接推出等價。

## 5. 可核算反例

### 反例A：連N完全外生也會有相反dual方向

兩個等機率場景，δ=.05、s=10：

| 場景 | N | V | V/N | (V−δN)/s |
|---|---:|---:|---:|---:|
| 小場景 | 10 | 1 | .10 | .05 |
| 大場景 | 1000 | 10 | .01 | −4 |

`E[V/N]=.055>.05`，現有期望比例殘差為+.005；
`E[V]/E[N]=11/1010≈.010891<.05`，count-surplus期望為−1.975。
它們對不同研究目標給相反更新方向。這不是把一個固定η調小就能消掉的差異。

### 反例B：省略δN會改同state候選排序

固定μ=1、s=10、δ=.05，兩候選除delay外的F完全相同：

| 候選 | N | V | DVP | 現行delay reward −V/s | pooled一致reward −(V−δN)/s |
|---|---:|---:|---:|---:|---:|
| a | 100 | 4 | .04 | −.4 | +.1 |
| b | 1000 | 20 | .02 | −2 | +3 |

現行cost偏好a，pooled surplus偏好b。兩者差異不是常數。這是固定乘子下的
排序反例，不是宣稱此兩候選在完整primal-dual收斂後一定造成哪種真實EE差異；
F固定也只是用來隔離數學項。

### 反例C：用總episode N除尾段V，仍可能錯誤

snapshot前已有N_pre=100、V_pre=10。候選a尾段N=0、V=0，候選b尾段N=100、V=0。
真實完整DVP分別 .10、.05；單看兩者 `V_tail/N_total` 都是0。
若N_total會隨候選改變，過去的 `V_pre/N_total` 不是同state的action-independent
常數，不能從counterfactual目標中省略。這正是只對尾段v_t除最終N的危險。

## 6. N=0必須先選語意

現有程式把DVP記None並跳過dual，未提供一個自動正確的研究定義：

- **無條件mean ratio、約定D(0,0)=0**：空episode的殘差為−δ，理應下降μ；現行
  skip與這個定義不同。
- **只在N>0的episodes條件平均**：可以用等價constraint
  `E[1_{N>0}·(V/N−δ)]≤0`（且Pr(N>0)>0）。空集sample residual為0與skip相容；
  但若Pr(N>0)受政策影響，primal中的 `+μδ·1_{N>0}` 不是可一律省略的常數。
  若所有episode都不產包，條件DVP仍未定義，不能稱滿足5%。
- **pooled constraint**：N=V=0時 `(V−δN)/s=0`，dual無變化是相容的；整個
  E[N]=0的政策仍不在ratio的定義域，需宣告拒絕／最低offered-load／服務量條件。

因此獨立critic的首輪可明確限制到目前已有的完整、N>0 cohort，另記任何空集
為不可評分；不要默默把正式None改成0，也不要改封包生成來迴避此問題。

## 7. 可執行的最小數學一致離線 H1 規格

以下是供獨立critic副本的**實驗規格**，不是正式碼變更或已完成的訓練結果。
保留現有actor、routing、角色、完整500秒、state/action schema及候選續行政策，
只從既有完整軌跡重建reward/MC labels。以來源scene切分train/validation/test，
同scene四snapshot及候選不得跨split。凍結λ/μ，禁止取待檢驗critic的估值當標籤。

### 首要：H1-episodic-ratio，保留原dual比例語意的假說

取預先宣告、只由TRAIN子集決定的固定正N_ref，K=N_ref/s；不可逐episode或依
held-out結果重選K。以deadline-window raw counts累加：

```text
N_(t+1) = N_t+n_t;  V_(t+1) = V_t+v_t
D_t = V_t/N_t if N_t>0 else 0      # 中間累計值的邊界約定
c_t^E = K·[D_(t+1)−D_t−δ·done_t]
r_t^E = f_t−μ·c_t^E
```

在N_T>0、γ=1、D_0=0、唯一真terminal下：

```text
Σ_t c_t^E = K·(V_T/N_T−δ)
Σ_t r_t^E = F−μK·(V_T/N_T−δ)
```

這是 `K·g_E` 的一致Lagrangian；原 `μ←[μ+η(D_T−δ)]₊` 等於對scaled constraint
用步長η/K，**K固定時是合法常數預條件**。此處K只是為保持和原cost約略相近的
數值尺度，不宣稱每一個episode的舊／新扣款都完全相同。

注意：

1. D的increment可以是負值（新增加timely eligible包會降低累計比例），不可
   clip成非負、只懲罰增加、或另除當秒n_t，否則不再telescoping。
2. `−δ·done`只出現一次。它在所有非空完整episode中是固定offset，保留它可使
   目標、乘子與絕對標籤的契約完整；不代表它單獨改變同state候選排序。
3. 從snapshot k分支時，必須由**來源prefix**初始化V_k、N_k，不能從0重設。
   此時尾段cost為 `K(D_T−D_k−δ)`；相對完整目標只差同state常數 `−KD_k`，
   候選排序仍正確，也處理反例C。
4. 原 movement observation的619維schema沒有累計V/N：
   `movement_feature_schema.py:14–123`及`centralized_movement.py:479–489`的global
   只有coverage、found ratio、remaining time。因此在**不改原網路輸入**的副本中，
   這只能檢驗現有observation下的MC函數擬合／可表示性；不能聲稱已建立完整
   Markov reward或保證原Bellman bootstrap正確。若要線上TD版本，需另外研究
   狀態資訊及歷史充分性，不能本輪默默擴充。
5. 用同一已凍結continuation的Monte Carlo return監督，可避開新reward的
   bootstrap目標相依問題；它不等於證明對所有未來channel事件的精確期望Q。
   需要獨立未來事件重複才可識別其期望／變異。

### 條件性次要：H1-pooled-surplus

只有研究目標選定pooled DVP時，才用：

```text
c_t^P = (v_t−δn_t)/s
r_t^P = f_t−μc_t^P
Σ_t c_t^P = (V−δN)/s
```

這個版本最小且可加；snapshot前的cost是同state常數，可取真尾段標籤。
若將來研究其完整primal-dual訓練，dual也需使用一致的surplus殘差，或對其
期望採宣告的正全局預條件；不能沿用逐sample V/N再稱完全同一目標。本輪獨立
critic凍結μ，不執行這項正式dual修改。

### 兩個離線版本共同的驗收與解讀邊界

- 使用既有raw n_t/v_t與source prefix，逐集核對Σn=N、Σv=V；N>0且0≤V≤N。
  f_t按authoritative signed reward分項重建，不能由成本金額猜包數。
- 舊／新labels使用相同完整終點與γ=1；若要仿replay float32，兩組應明確一致地
  cast最終per-step reward再加總，另記高精度恒等式殘差，避免把量化誤差當H1。
- 每組保留原Critic架構、encoding、LR等；μ/λ及continuation固定。source scene
  disjoint切分後，才比較held-out同state Q1排序、第一名與regret；training loss
  下降不能單獨當作控制改善。
- 新critic不接管環境，不更新actor/router，不改正式checkpoint。這只回答
  「同一資料及policy下，哪種目標較可擬合／較一致」，不能預告重訓後EE會提高。
- H1-episodic與H1-pooled是不同研究假說；兩個結果都不能在缺研究原式時直接
  命名為「正確版」。即使新label較易擬合，也不能單獨證明原目標不當或dual是
  全部歷史EE差距的原因。

本次已驗證的是程式公式、母體與上述代數／反例。獨立critic受控測試的結果
由另一實驗輸出負責，本文沒有把尚未執行的預期寫成改善結論。
