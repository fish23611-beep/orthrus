# Round 2A：M1b / D1 源码取证、1,670 次首报闭窗解剖与传播衰减有效性诊断（m1b_d1_audit.md）

> **生成时间**：`2026-12-22 20:48:48`｜**覆盖格数**：`30/30`｜**首报闭窗取证全集**：原 `P1/H` 全部 **`1,670`** 次首次发射（`526 TP + 1144 FP`，严格记录实际首次发射闭窗证据，零全期峰值替代）。

## 1. 源码路径、M1b 实际得分分支、原 D1 绕过机制与锁定变体 `B` 键定义

### 1.1 关键源码路径
- **M1b 区域构建与协作得分**：`./src/paper2/backend.py`（`_extract_region_terminals` L1057–L1076、`compute_m1b_corroboration` L1079–L1257、`eval_split_m1b` L1260–L1398）与 `backend_v2.py`（`eval_split_m1b_v2` L709–L899，在 TC6 P1 中以 `enable_proc_bridge=False` 直接委派至 `eval_split_m1b`）。
- **原 D1 归因、OOF 池与流式发射**：`experiments/p1/phase2b_tc6_p1/20261222_p1_vs_9g/scripts/eval_stream_cell.py`（`compute_m1b_corroboration_decomp` L163–L340、`_coorigin_key` L347–L356、`_attribution` L359–L390、`_apply_damping` L413–L422、`run_strict_causal_stream_configs` L557–L885、`fit_val_calibrations_all3` L892–L1029）。

### 1.2 M1b 两大得分分支与原 D1 精确绕过机制
在每个 15 分钟闭窗的 30 分钟因果回看子图 `g_hz`（`[w_cur-1, w_cur]`）中，`_extract_region_terminals` 对区域 `reg_eids` 内满足 `q[e] >= tw` 且 `node_gamma[w] * q[e] >= tw` 的节点记录最大有效边 `term_nom[w]`（`is_terminal = True`）。`compute_m1b_corroboration` 沿区域内全部边（含被局部追踪拉入的低分普通边）做 3 跳前向/后向因果 BFS，按粗粒度语义组 `edge_coarse_key = (actor_role, peer_cat, rel_group)` 取最大跳衰减支持度 `wd = sqrt(gamma_u * gamma_v) * q[e] * 0.85^dh`，保留前 `top_m_groups = 3` 组 `c_vals`：
1. **终结分支（`is_terminal = True`，直接候选 + 外部协作）**：要求 `len(coarse_gmax) >= 1` 且存在 `stage != nom_st`，得分 `corrob = gamma_x * (self_q + ext)`（可加分解：`d = gamma_x * self_q`，`p = gamma_x * ext`）。在原 `_attribution` 中，因 `x in term_nom` 且 `-ranks[x][0] == best[x]['corrob']`，`x` 进入 `edges_d1` 并按单边键 `(actor, win, rel, inflow, node_cat_id)` 参与原 `D1` 计数与 `1/sqrt(m_d1)` 衰减。
2. **非终结分支（`is_terminal = False`，纯 M1b 传播）**：要求 `len(coarse_gmax) >= 2` 且至少覆盖 2 个不同 `stage`，得分 `corrob = gamma_x * 0.85 * (c_vals[0] + rest)`（纯传播：`d = 0`，`p = corrob`；其中主支持组 `c_vals[0]` 恒占总分 `>74.8%`，因 `rest <= 0.25*(1+0.5*ln2)*c_vals[0] = 0.3366*c_vals[0]`）。**精确绕过原因**：在原 `_attribution` 中，`for e in region` 仅收录 `n in nom` 的节点，因此所有以 `is_terminal = False` 获胜的被动实体均**完全不进入 `edges_d1` / `keys_d1` / `ms_d1`**，即使数百个同类别缓存文件在同一窗口被同一异常主体的同一协作组同时拉高，也永远以 `m = 1` 零衰减直通阈值与 V1。

### 1.3 全 30 格统一锁定的变体 `B` 分组键与衰减规则
- **Subject（`node_type == 0`）**：恒 `m = 1`，不变。
- **原直接候选 `D1`（被动实体且 `x in edges_d1`，即获胜区域 `is_terminal = True`）**：完全保留原键 `(actor, win, rel, inflow, node_cat_id)` 与原 `1/sqrt(m_d1)` 衰减，不重复衰减。
- **未获原 D1 衰减的被动传播节点（被动实体且 `x in best` 且 `x not in edges_d1`，即获胜区域 `is_terminal = False`，纯传播 `d = 0, p = corrob`）**：
  - 追踪获胜区域中贡献最大的主支持组 `c_vals[0]` 的获胜边 `e_top`（平局沿用原确定性次序 `_tie_edge(g, eid, un)`），解析主体 `source_actor = g.edge_actor[e_top]` 与窗口桶 `win = t_first[e_top] // 900s`；
  - 若 `source_actor` 为 `Subject`（全 6 集 5,856 万条 TEST 边中 100.00% 满足 `node_type[edge_actor] == 0`），统一赋予键 **`(source_actor, win, 'm1b_prop', node_cat_id)`**；
  - 在阈值筛选、V1 否决与去已发射之前，按当前闭窗可见、同键的不同被动实体计数 `m`，应用 **`co_new = 0 + p / sqrt(m)`**；无法映射主体则保持原值（不合并未知簇）。
- **无法映射主体占比统计（全 30 格）**：VAL OOF 共 `26,216` 次被动传播候选，无法映射 **`0`** 次（`0.0000%`）；TEST 共 `90,932` 次被动传播候选，无法映射 **`0`** 次（`0.0000%`）。
- **`AB` 与 `A` 等价性实证（全 30 格）**：`AB` 与 `A` 在 `26/30` 格上 VAL OOF 与 TEST 输入/得分/阈值严格相等（全 30 格 VAL 逐窗 `co` 差异节点数 = `0`，TEST 逐窗 `co` 差异节点数 = `44`）。

## 2. 原 `P1/H` 全 30 格 1,670 次首次发射闭窗分支分布与被动实体 2×2 交叉表

### 2.1 按实体类型 × 分支 × 原 D1 入组汇总（全部 1,670 次首报闭窗）

| 实体类型 | 发射分支 (`branch`) | 原 `D1` 入组 | TP | FP | 合计 | TP 占全 TP% | FP 占全 FP% |
|---|---|---|---:|---:|---:|---:|---:|
| `File` | `T1_passive_direct_d1` | `True` | 56 | 11 | 67 | 10.65% | 0.96% |
| `File` | `T1_passive_prop_bypass` | `False` | 17 | 605 | 622 | 3.23% | 52.88% |
| `Netflow` | `T1_passive_direct_d1` | `True` | 34 | 113 | 147 | 6.46% | 9.88% |
| `Netflow` | `T1_passive_prop_bypass` | `False` | 0 | 5 | 5 | 0.00% | 0.44% |
| `Subject` | `T1_subject_direct` | `True` | 234 | 255 | 489 | 44.49% | 22.29% |
| `Subject` | `T1_subject_prop` | `False` | 117 | 67 | 184 | 22.24% | 5.86% |
| `Subject` | `T2_single_subject` | `False` | 8 | 14 | 22 | 1.52% | 1.22% |
| `Subject` | `T2_single_subject` | `True` | 60 | 74 | 134 | 11.41% | 6.47% |
| **合计** | **全部分支** | — | **526** | **1144** | **1670** | **100.00%** | **100.00%** |

### 2.2 被动实体（`File / Netflow`）首次发射闭窗 `is_terminal × (自身有效边达 tw)` 交叉表

> 注：“自身有效边达 `tw`”按源码 `eval_split_m1b` / `_extract_region_terminals` 比较符定义为当前 30 分钟因果回看窗口 `g_hz` 内存在与该实体相连的边满足 `q[e] >= tw` 且 `node_gamma[x] * q[e] >= tw`。

| `is_terminal`（获胜 M1b 区域） | 因果回看内自身有效边 `>= tw` | File TP | File FP | Netflow TP | Netflow FP | 被动 TP 合计 | 被动 FP 合计 | 被动总计 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `True` | `True` | 56 | 11 | 34 | 113 | **90** | **124** | **214** |
| `True` | `False` | 0 | 0 | 0 | 0 | **0** | **0** | **0** |
| `False` | `True` | 0 | 1 | 0 | 0 | **0** | **1** | **1** |
| `False` | `False` | 17 | 604 | 0 | 5 | **17** | **609** | **626** |
| **被动合计** | — | 73 | 616 | 34 | 118 | **107** | **734** | **841** |

- **加权有效边 vs 未加权 `q >= tw` 核查**：被动实体首次发射中满足 `own_max_q >= tw` 但 `gamma * q < tw` 的记录共 **`0`** 次（`0 TP + 0 FP`）。

### 2.3 分数据集被动实体首报闭窗分解（`direct_d1` vs `prop_bypass`）

| 数据集 | 被动 Direct-D1 TP/FP | 被动 Prop-Bypass TP/FP | Subject T1/T2 TP/FP | 原 `P1/H` 合计 TP/FP |
|---|---:|---:|---:|---:|
| `THEIA_E3` | `54/10` | `9/30` | `263/86` | `326/126` |
| `CADETS_E3` | `26/2` | `2/0` | `53/8` | `81/10` |
| `CLEARSCOPE_E3` | `0/0` | `6/573` | `0/96` | `6/669` |
| `THEIA_E5` | `10/1` | `0/0` | `43/52` | `53/53` |
| `CADETS_E5` | `0/106` | `0/7` | `30/68` | `30/181` |
| `CLEARSCOPE_E5` | `0/5` | `0/0` | `30/100` | `30/105` |

## 3. `CLEARSCOPE_E3` 专项取证：6 次 File TP vs 573 次 File FP 精确绕过解剖

### 3.1 `CLEARSCOPE_E3` 全部 6 次 File TP 明细（去重不同 UUID 数 = **`2`**）

| 种子 | UUID | 模板 | `emit_win` | `is_term` | `own_eff>=tw` (`max_q`) | 分支 | 主导传播源主体 (`source_actor_tpl` / `nid` / `dh`) | `b_m` | `co_p1h -> co_b` (`thr`) | `V1 u` | `B_frz` / `B` / `A` 留存 |
|---:|---|---|---:|---|---|---|---:|---:|---:|---:|---|
| S2 | `81F7E43E-1BCA-6D06-ECAB-F1F199534E66` | `file:/data/data/org.mozilla.fennec_firefox_dev/cache/nz9885vc.default/cache2/entries/<CACHE>` | `1692744` | `False` | `False` (`1.722`) | `T1_passive_prop_bypass` | `subject:org.mozilla.fennec_firefox_dev` (`290269`, dh=1) | `143` | `8.232 -> 0.688` (`3.741`) | `0.9968` | `失/失/失` |
| S2 | `E08C2DF8-B62A-2599-B3CA-7FEC28B4EB83` | `file:/data/data/org.mozilla.fennec_firefox_dev/cache/nz9885vc.default/cache2/entries/<CACHE>` | `1692744` | `False` | `False` (`1.722`) | `T1_passive_prop_bypass` | `subject:org.mozilla.fennec_firefox_dev` (`290269`, dh=1) | `143` | `8.205 -> 0.686` (`3.741`) | `0.9968` | `失/失/失` |
| S3 | `81F7E43E-1BCA-6D06-ECAB-F1F199534E66` | `file:/data/data/org.mozilla.fennec_firefox_dev/cache/nz9885vc.default/cache2/entries/<CACHE>` | `1692744` | `False` | `False` (`1.776`) | `T1_passive_prop_bypass` | `subject:org.mozilla.fennec_firefox_dev` (`290269`, dh=1) | `143` | `13.711 -> 1.147` (`3.351`) | `0.9941` | `失/失/失` |
| S3 | `E08C2DF8-B62A-2599-B3CA-7FEC28B4EB83` | `file:/data/data/org.mozilla.fennec_firefox_dev/cache/nz9885vc.default/cache2/entries/<CACHE>` | `1692744` | `False` | `False` (`1.776`) | `T1_passive_prop_bypass` | `subject:org.mozilla.fennec_firefox_dev` (`290269`, dh=1) | `143` | `13.711 -> 1.147` (`3.351`) | `0.9941` | `失/失/失` |
| S4 | `81F7E43E-1BCA-6D06-ECAB-F1F199534E66` | `file:/data/data/org.mozilla.fennec_firefox_dev/cache/nz9885vc.default/cache2/entries/<CACHE>` | `1692744` | `False` | `False` (`1.801`) | `T1_passive_prop_bypass` | `subject:org.mozilla.fennec_firefox_dev` (`290269`, dh=1) | `175` | `9.181 -> 0.694` (`3.739`) | `0.9975` | `失/失/失` |
| S4 | `E08C2DF8-B62A-2599-B3CA-7FEC28B4EB83` | `file:/data/data/org.mozilla.fennec_firefox_dev/cache/nz9885vc.default/cache2/entries/<CACHE>` | `1692744` | `False` | `False` (`1.801`) | `T1_passive_prop_bypass` | `subject:org.mozilla.fennec_firefox_dev` (`290269`, dh=1) | `175` | `9.181 -> 0.694` (`3.739`) | `0.9975` | `失/失/失` |

- **核实结论**：`CLEARSCOPE_E3` 全部 `6` 次 File TP 对应 **`2`** 个不同 UUID（`81F7E43E-1BCA-6D06-ECAB-F1F199534E66, E08C2DF8-B62A-2599-B3CA-7FEC28B4EB83`），触发路径签名集：`[('subject:org.mozilla.fennec_firefox_dev', 'T1_passive_prop_bypass', False, False)]`。

### 3.2 `CLEARSCOPE_E3` 全部 573 次 File FP（含 553 次 Firefox 缓存主模板）精确绕过原因

| 子集 | 总数 | `is_term=False` | `own_eff>=tw` | `own_q>=tw` | 原 `D1` 入组 | `B` 成功归因传播源 | 首报窗 `co_b<=thr` | `B_frz` 最终消失 | `B` 最终消失 | `A` 最终消失 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Firefox 缓存主模板 (`cache/nz9885vc.default...`) | 553 | 553 | 0 | 0 | 0 | 553 | 550 | 550 | 550 | 553 |
| 其余 `CLEARSCOPE_E3` File FP | 20 | 20 | 1 | 1 | 0 | 20 | 7 | 6 | 6 | 19 |
| **`CLEARSCOPE_E3` 全部 File FP 合计** | 573 | 573 | 1 | 1 | 0 | 573 | 557 | 556 | 556 | 572 |

## 4. 核心有效性诊断：三个硬数字（检验簇大小 `m` 是否足够）与 `CLEARSCOPE_E3` S1–S4 簇大小 `m` 分布

### 4.1 原 `P1/H` 首报闭窗按原 `thr` 分 TP / FP 统计三数对照

> 定义：① **成功归因到传播源数**（原未入 D1 的被动传播节点在首报闭窗成功映射 `Subject` 传播源）；② **首报窗衰减跌破原 `thr` 数**（① 中在首报闭窗满足 `co_b <= thr_p1h`，即簇大小 `m` 足够）；③ **完整 `B_frz` 回放后最终消失数**（全流式回放后在 `B_frz` 中不再发射；括号内为 ① 中最终消失数，检验是否存在后续窗口重现）。

| 范围 | 类别 | 原 `P1/H` 首报总数 | ① 成功归因到传播源 (`b_prop_attr`) | ② 衰减后 `co_b <= thr_p1h` | ③ 完整 `B_frz` 最终消失（①中消失） | 后续窗重现数 (`② - ①中③`) |
|---|---|---:|---:|---:|---:|---:|
| 全 30 格全部实体 | **TP** | 526 | **17** | **6** | **6** (6) | 0 |
| 全 30 格全部实体 | **FP** | 1144 | **610** | **585** | **584** (584) | 1 |
| 全 30 格被动实体 (`File/Netflow`) | **TP** | 107 | **17** | **6** | **6** (6) | 0 |
| 全 30 格被动实体 (`File/Netflow`) | **FP** | 734 | **610** | **585** | **584** (584) | 1 |
| 仅 `CLEARSCOPE_E3` 被动实体 | **TP** | 6 | **6** | **6** | **6** (6) | 0 |
| 仅 `CLEARSCOPE_E3` 被动实体 | **FP** | 573 | **573** | **557** | **556** (556) | 1 |
| 去 `CLEARSCOPE_E3` 其余 5 集被动实体 | **TP** | 101 | **11** | **0** | **0** (0) | 0 |
| 去 `CLEARSCOPE_E3` 其余 5 集被动实体 | **FP** | 161 | **37** | **28** | **28** (28) | 0 |

### 4.2 `CLEARSCOPE_E3` S1–S4 实际传播簇大小 `m` 分布（验证是否因拆簇导致 `m` 偏小）

| 种子 | 原 `P1/H` File FP 首报数 | `m=1` | `2<=m<=4` | `5<=m<=15` | `16<=m<=50` | `m>50` | 中位 `m` / 范围 | 头部传播簇 (`actor`, `win`, `cat`, `max_m`, `P1/H超阈FP -> B_frz留存FP`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| S1 | 130 | 1 | 2 | 1 | 0 | 126 | 127 (`1–225`) | `subject:org.mozilla.fennec_firefox_dev` w=1692742 `file:/data/data/org.mozilla.fennec_firefox_dev|*` m=225 (126->0); `subject:org.mozilla.fennec_firefox_dev` w=1692742 `file:/data/data/org.mozilla.fennec_firefox_dev|*.tmp` m=2 (2->0); `subject:org.mozilla.fennec_firefox_dev` w=1692742 `file:/data/data/org.mozilla.fennec_firefox_dev|*.other` m=8 (1->1) |
| S2 | 148 | 1 | 3 | 1 | 0 | 143 | 179 (`1–219`) | `subject:org.mozilla.fennec_firefox_dev` w=1692744 `file:/data/data/org.mozilla.fennec_firefox_dev|*` m=143 (140->0); `subject:org.mozilla.fennec_firefox_dev` w=1692742 `file:/data/data/org.mozilla.fennec_firefox_dev|*` m=219 (127->0); `subject:org.mozilla.fennec_firefox_dev` w=1692742 `file:/data/data/org.mozilla.fennec_firefox_dev|*.tmp` m=2 (2->2) |
| S3 | 146 | 1 | 3 | 1 | 0 | 141 | 176 (`1–238`) | `subject:org.mozilla.fennec_firefox_dev` w=1692744 `file:/data/data/org.mozilla.fennec_firefox_dev|*` m=143 (140->0); `subject:org.mozilla.fennec_firefox_dev` w=1692742 `file:/data/data/org.mozilla.fennec_firefox_dev|*` m=238 (127->0); `subject:org.mozilla.fennec_firefox_dev` w=1692742 `file:/data/data/org.mozilla.fennec_firefox_dev|*.tmp` m=2 (2->2) |
| S4 | 149 | 1 | 3 | 1 | 0 | 144 | 151 (`1–239`) | `subject:org.mozilla.fennec_firefox_dev` w=1692744 `file:/data/data/org.mozilla.fennec_firefox_dev|*` m=175 (140->0); `subject:org.mozilla.fennec_firefox_dev` w=1692742 `file:/data/data/org.mozilla.fennec_firefox_dev|*` m=239 (128->0); `subject:org.mozilla.fennec_firefox_dev` w=1692742 `file:/data/data/org.mozilla.fennec_firefox_dev|*.tmp` m=2 (2->2) |

### 4.3 其余 5 集非终结被动传播首报影响核查

- 其余 5 集共 `11` 次被动传播 TP 与 `37` 次被动传播 FP；其中 `B_frz` 最终消失 **`0`** 个 TP 与 **`28`** 个 FP。

| 数据集 | 种子 | UUID | 类型 | 模板 | `b_m` | `co_p1h -> co_b` (`thr`) | `B_frz` / `B` / `A` 留存 |
|---|---:|---|---|---|---:|---:|---|
| `CADETS_E3` | S0 | `E5F1BC5B-052D-3F5F-AD05-928A8F3FF746` | `File` | `file:/var/log/netlog` | `1` | `5.282 -> 5.282` (`4.253`) | `存/存/失` |
| `CADETS_E3` | S4 | `E5F1BC5B-052D-3F5F-AD05-928A8F3FF746` | `File` | `file:/var/log/netlog` | `1` | `4.542 -> 4.542` (`4.378`) | `存/存/失` |
| `THEIA_E3` | S0 | `0100D00F-1D12-1E00-0000-00009F8F0C12` | `File` | `file:/var/log/xdev` | `1` | `5.464 -> 5.464` (`4.743`) | `存/存/失` |
| `THEIA_E3` | S0 | `0100D00F-A60F-2400-0000-0000A43DD030` | `File` | `file:/tmp/memtrace.so` | `1` | `4.995 -> 4.995` (`4.743`) | `存/存/失` |
| `THEIA_E3` | S1 | `0100D00F-1D12-1E00-0000-00009F8F0C12` | `File` | `file:/var/log/xdev` | `1` | `5.524 -> 5.524` (`4.662`) | `存/存/失` |
| `THEIA_E3` | S2 | `0100D00F-1D12-1E00-0000-00009F8F0C12` | `File` | `file:/var/log/xdev` | `1` | `5.280 -> 5.280` (`4.712`) | `存/存/失` |
| `THEIA_E3` | S2 | `0100D00F-A60F-2400-0000-0000A43DD030` | `File` | `file:/tmp/memtrace.so` | `1` | `4.913 -> 4.913` (`4.712`) | `存/存/失` |
| `THEIA_E3` | S3 | `0100D00F-1D12-1E00-0000-00009F8F0C12` | `File` | `file:/var/log/xdev` | `1` | `6.576 -> 6.576` (`4.476`) | `存/存/失` |
| `THEIA_E3` | S3 | `0100D00F-A60F-2400-0000-0000A43DD030` | `File` | `file:/tmp/memtrace.so` | `1` | `5.866 -> 5.866` (`4.476`) | `存/存/失` |
| `THEIA_E3` | S4 | `0100D00F-1D12-1E00-0000-00009F8F0C12` | `File` | `file:/var/log/xdev` | `1` | `4.707 -> 4.707` (`4.521`) | `存/存/失` |
| `THEIA_E3` | S4 | `0100D00F-A60F-2400-0000-0000A43DD030` | `File` | `file:/tmp/memtrace.so` | `1` | `4.671 -> 4.671` (`4.521`) | `存/存/失` |
