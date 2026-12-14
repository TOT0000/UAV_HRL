# Delay 封包母體與生命週期稽核

日期：2026-12-09。這是程式與 PacketEngine 單元測試核查，未修改正式 reward、
封包生成、角色、routing、critic controls script／plan 或既有正式資料；沒有
optimizer construction／step、actor/router訓練或完整環境 rollout。

## 已確認的統計母體

N 是正式生成且 `qos_eligible=True` 的唯一封包總數，不是送達數、routing決策數、
隊首數或傳輸完成數。V 是其中未能 timely 完成的唯一封包數，包含 SR 等待、
UAV 隊後、部分傳輸及最後未交付者。Late complete 可以增加 Complete useful
bits／EE，但不會撤銷該包的違規。Partial final-hop bits沒有完整交付時，不增加
Complete useful bits。

| 程式位置／函式 | 母體或去重行為 |
|---|---|
| `Packet_scheduler_v1.py:1123–1255`，`_new_packet` | 配發唯一packet ID；1236–1254在生成時增加eligible，並保存deadline record／bucket。 |
| `Packet_scheduler_v1.py:1267–1314`，`create_packet/create_sr_packet` | 正式FOV與COM生成即QoS eligible；SR內尚未S2U完成也在N中。 |
| `Packet_scheduler_v1.py:1070–1095`，`_mark_routing_stage_eligible` | Routing eligibility另計，已有flag則不再增加；不是重新加入system N。 |
| `Packet_scheduler_v1.py:1460–1466`，`system_qos_counts` | authoritative system V=`total_violated`，N=FOV/COM eligible總和。 |
| `Packet_scheduler_v1.py:1745–1775`，`deadline_window_qos_counts` | 按absolute deadline位於(start,end]的母體取得n_t；v_t=n_t−該批timely完成者，不看是否正被隊首服務。 |
| `Packet_scheduler_v1.py:1866–1903`，`_count_violation/_mark_deadline_violation` | `violation_counted`確保一包只增加一次terminal/system違規；重複settlement不再增加。 |
| `Packet_scheduler_v1.py:640–645,1948–1954` | continue模式不在deadline移除封包；`next_packet_deadline`回inf、`expire_packets`回空，允許之後late delivery。 |
| `Packet_scheduler_v1.py:3173–3247`，`_count_complete_gs_delivery` | `complete_gs_delivery_counted`防止重複goodput；timely/late分開，FOV乘生成時coverage。 |
| `Packet_scheduler_v1.py:3363–3380`等late-completion路徑 | 完整late useful bits先計入，再以`late_delivered`終結並增加一次違規。 |
| `Packet_scheduler_v1.py:5307–5321`，`finalize_episode` | 剩餘QoS eligible包結為terminal violation；不要求已送達或已作routing decision。 |
| `Packet_scheduler_v1.py:5332–5388`，`packet_metric_summary` | terminal outcomes依task守恆；eligible與terminal分類核對；N=0的probability為None。 |

### Continue 模式的兩個「計數時間」不能混淆

Movement 的 deadline-window cost 與 `engine.total_violated` 不是每個中間時刻都
相同的累積量：

1. continue模式中，一個還在排隊、deadline已過的包，會在其deadline所在的
   window貢獻一次v_t，即使仍active、尚未late完成。
2. `total_violated`／`violation_counted`通常到late完成或terminal settlement才
   增加；因此中途可能是window已算違規、terminal counter尚未增加。
3. 正式回合結束、所有deadline在horizon內並完成settlement後，`Σv_t=V`。
   不可用每秒terminal counter差值替換movement v_t，亦不可再額外把terminal
   V加到已加總的window cost，否則同一包重複扣款。

新測試以一包先WAIT兩個0.25s slots、deadline=.1s，驗證0至.5s的window為
N=1/V=1時該包仍active且`system_qos_counts=(0,1)`；之後late完成增加100 useful
bits、system計數變(1,1)，重複finalize後仍是(1,1)、唯一terminal ID只有一筆。
這不是封包漏算或重算，而是兩種計數的入帳時機不同。

## 期限窗口與生成N：相等需要的條件

生成N是在create時立即增加；window n_t則按deadline時間入帳。因此回合中途的
`Σ_{τ≤t}n_τ`一般不等於「到t已生成的包數」。只有所有QoS eligible包的deadline
都落在完整、不重疊的(0,T]窗口聯集，整集sum才與creation N相同。

正式路徑有以下保護：

- `HRL_task_aware.py:3124–3132`：cutoff不晚於`T−max(task_deadline)`。
- `Packet_scheduler_v1.py:2938–2945,3021–3027,3052–3054`：生成排程與事件實現
  都限制generation time≤cutoff。
- 正式deadline皆正，`deadline_abs=generation_time+task_deadline`
  （`Packet_scheduler_v1.py:1144,1164–1165`），故所有正式deadline位於(0,T]。
- 目前production T=500s，FOV=15ms、COM=10ms，cutoff=499.985s；參見
  `experiment_config.py`的production constants與
  `tests/test_gs_progress_routing_contract.py:199–214`。
- `HRL_task_aware.py:5010–5031,5695–5709`實際累加每秒window並與episode
  authoritative N/V相等作assertion，沒有只依文件假定守恆。

新測試一個T=2s的toy fixture，在合法cutoff=1.5s與deadlines≤.5s下，兩個包
（一SR、一UAV）分別落在相鄰期限窗口，核對sum N=creation N=2、sum V=final V=2。
這只是單元案例，不替代或縮短正式500s實驗。

相反，PacketEngine的低階`create_sr_packet`本身可被人工直接呼叫，繞過正式
generation scheduler；`finalize_episode`也接受任意時間。另一負例直接生成
deadline=2s的包卻在T=1s強制finalize，system=(V=1,N=1)但(0,1] window為0/0。
這個不相等是預期的反例，說明不能把「任意提前finalize的fixture」當作正式
cutoff下的守恆反證。人工重寫deadline、重複加同一window、略過window或未滿足
cutoff條件，也不享有該恒等式。

## 本次實際執行的測試與限制

專案env缺少pytest；首次`import pytest`即`ModuleNotFoundError`，未進入任何
test，沒有安裝套件或換執行環境。因此未宣稱原pytest suite已通過。

改以內建unittest選擇既有TestCase：

- `test_contract_alignment_v9.py`的SR立即eligible、重複finalize及HOL歷史等待。
- `test_com_qos_fov_canonical_contracts.py`的activated COM、S2U只改routing
  eligibility、deadline重複settlement、terminal SR queue。
- `test_routing_immediate_cost.py`的pre-S2U、S2U完成、mid-slot deadline、UAV
  queue-tail及receiver-WAIT不誤收incoming包成本。
- `test_packet_qos_flow.py`的cutoff、deadline／partial及partial-final-hop goodput。
- `test_gs_progress_routing_contract.py`的production deadline/cutoff。
- `test_paper_packet_metrics.py`的terminal分類與唯一ID守恆；
  `test_packet_fifo.py`的partial hop留在sender、receiver lock及完整到達。

新增 `tests/test_delay_packet_population_audit.py`，只為目前框架不可執行或未有
直接組合斷言的情境補證據：

- 五個新PacketEngine案例：late-continue的window/terminal兩階段、partial HOL
  與隊後都進system母體、真正未啟動SR的N=0、合法cutoff的sum守恆、提前finalize
  的必要條件反例。
- 原 `test_performance_reassignment.py:109–122` 的window測試，與
  `test_event_time_packet_service.py:565–586` 的formal partial-terminal測試，兩個
  不使用pytest fixtures/helpers的**原test body**以AST原樣載入，交由unittest跑。
  沒有提供pytest shim、沒有刪掉原assert；fixture只載入既有小型deterministic
  `EventCapacityEnvironment`定義，沒有模型或optimizer。

實測分兩輪，證據分開保留：

| 執行 | 結果 | 證據 |
|---|---|---|
| 既有fixture廣篩＋初版補充 | 30項：23通過、7失敗，exit=1 | `results/delay_dual_diagnosis/20261209_v1/packet_population_tests.json/.log` |
| 聚焦人口守恆、補充缺項 | 25項全通過，exit=0；2.516s（含import） | `results/delay_dual_diagnosis/20261209_v1/packet_population_focused_tests.json/.log` |

兩輪均在import前設定CPU/NVML環境；測試程序將Adam/AdamW/SGD/RMSprop的
construction及step設成禁止，guard呼叫數=0。沒有訓練更新或修改正式模型。

### 七個既有失敗沒有被重新分類成通過

1. `test_never_activated_session_has_missing_probability` 的fixture實際提供
   `assigned_gt_id=0`，只把in-range設False。在現行mission-clock契約下，斷線
   不能停止activated COM生成，因此得到4包，與舊期待0包相衝突。這不是N母體
   漏包；真正`assigned_gt_id=None`的新case得到N=0、DVP=None。
2. `test_routing_immediate_cost.py` 的a/b/c/d/f與episode-finalization六例，fake
   policy硬選WAIT或receiver1，未遵守當前actual selection mask，分別在
   `HRL_task_aware.py:1691`報illegal action。它們在進入原成本斷言前失敗，不能
   當作該歸因行為已驗證，也不能當作已證明PacketEngine人口錯誤。

沒有改舊fixtures、放寬正式mask或改routing行為讓它們轉綠。聚焦25項中的pure
PacketEngine、合法S2U服務與新的partial-tail case核對母體；它們不替代上述
六個routing action歸因斷言的未決狀態。

### 重現本輪聚焦測試

完整選擇清單、環境、Python版本與實際結果已保存在JSON，可用同一env重跑：

```powershell
Set-Location 'C:\Users\admin\Desktop\112503003\UAV_HRL'
@'
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['PYTORCH_NVML_BASED_CUDA_CHECK']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import json, sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path('tests').resolve()))
import torch
def forbidden(*args, **kwargs):
    raise AssertionError('Packet-only audit forbids optimizer construction/steps')
for kind in (torch.optim.Adam,torch.optim.AdamW,torch.optim.SGD,torch.optim.RMSprop):
    kind.__init__=forbidden
    kind.step=forbidden
evidence=Path('../results/delay_dual_diagnosis/20261209_v1/packet_population_focused_tests.json')
names=json.loads(evidence.read_text(encoding='utf8'))['unittest_names']
result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names))
raise SystemExit(0 if result.wasSuccessful() else 1)
'@ | & '..\envs\uav_hrl\python.exe' -X utf8 -X faulthandler -
```

## 現有正式aggregate無法補出的逐packet-ID證據

本次證明的是**實作母體、計數時機與具體unit fixtures**，並非已列出所有正式
訓練／evaluation包的完整生命週期。

`movement_diagnosis_runner.py:276–277`在正式diagnosis config設
`collect_packet_outcomes=False`、artifact mode disabled。既有episode JSONL只有
總N/V與reward項；reward-step記錄與trajectory也只保存每interval n/v，沒有每包
當時的queue rank、partial-bit歷史、首次逾期上下游位置與每次routing decision ID。
加總正確不能反推出所有唯一packet-ID明細。

現存snapshot可能保存某些邊界之前的PacketEngine pool/outcomes／active queues，
可作局部核對；但四個snapshot及aggregate不是完整500秒、每個候選的逐事件ledger，
尤其最後snapshot後的新包不能僅從scalar軌跡補回。不能因此宣稱已逐ID排除所有
正式封包的重複歸因，或把routing learning cost覆蓋率等同system V/N守恆。

本稽核沒有以猜測ID、成本金額除權重、把未送達者排除、或改正式生成規則來
填補缺少的資料。數學約束的區別另見 `delay_constraint_math_audit.md`。
