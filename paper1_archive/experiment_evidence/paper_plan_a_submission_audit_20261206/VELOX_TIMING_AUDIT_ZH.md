# 任务一：VELOX 推理耗时与吞吐率统计口径专项审计报告

- **审计日期**：2026-12-06
- **任务状态**：**`PASS`**（所有统计口径差异均已 100% 追溯至源码行号、原始 JSON 与落盘日志，实现精确复现）
- **配套程序与机读输出**：
  - 确定性复算脚本：[throughput_recalculation.py](file:///mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/throughput_recalculation.py)
  - VELOX 逐种子明细表：[velox_per_seed_timing.csv](file:///mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/velox_per_seed_timing.csv)
  - 四系统口径与吞吐核验 JSON：[verified_throughput_comparison.json](file:///mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/verified_throughput_comparison.json)

---

## 1. 核心结论（Executive Summary）

`THEIA_E5` 上 VELOX 归档墙钟吞吐率 **`111,732.81 events/s`** 与「原始事件数 / 平均墙钟耗时」`14,605,144 / 227.4094 = 64,224.01 events/s` 之间的巨大差异（差值 `+73.97%`）已**完全查明**，并非数值录入笔误，而是由**三项叠加口径原因**精确产生：

1. **根本原因 1（主导项，贡献 `+73.42%` 差异）—— 统计量混用（公式 A vs 公式 B/C）叠加 Seed 1 NTFS/fuseblk 落盘 I/O 极端异常值**：
   - `generate_final_comparison.py`（[L281-L295](file:///mnt/datadisk/yby/mstc/main_comparison/generate_final_comparison.py#L281-L295)）对 3-seed 耗时取算术均值 `mean(t_i)`，同时对各种子吞吐率取算术均值 `mean(N_i / t_i)`（**公式 A**），并在下游 `recompute_plan_a_alpha100.py`（[L983-L996](file:///mnt/datadisk/yby/mstc/paper_plan_a_alpha100/recompute_plan_a_alpha100.py#L983-L996)）原样带入 Table 2。
   - 在 `THEIA_E5` 三个种子中，VELOX 纯 GPU 前向耗时高度稳定（`0.3507 / 0.3412 / 0.3387 s`），但 **Seed 1 的含 CSV 落盘墙钟耗时暴涨至 `490.2671 s`**（Seed 0 为 `95.9529 s`，Seed 2 为 `96.0081 s`，**5.11× 异常拉长**）。核查磁盘 CSV 文件修改时间戳证实，2026-11-30 `22:04–22:34` 期间向 NTFS（`fuseblk`）写入 177 个测试边损失 CSV（共 `773.5 MiB`）的磁盘写入速率由正常的 `~8.1 MiB/s` 骤降至 `1.62 MiB/s`（验证期 epoch 3/5 甚至跌至 `0.42–0.48 MiB/s`）。
   - 由于 `f(t) = N / t` 为严格凸函数，按 **Jensen 不等式**，当 `t_i = [95.9529, 490.2671, 96.0081] s` 出现 5.1× 异常值时：
     - **公式 A（各种子吞吐算术均值）**：`(152,700.22 + 29,885.80 + 152,612.40) / 3 = 111,732.81 events/s`（**精确复现归档值！**）
     - **公式 B / C（汇总吞吐 `mean(N)/mean(t) = sum(N)/sum(t)`）**：`14,652,027 / 227.409367 = 64,430.18 events/s`（相对公式 A 低 `42.3%`，即公式 A 虚高 `+73.42%`）。
     - 若排除受 NTFS I/O 抖动污染的 Seed 1（取中位数 Seed 2 或干净双种子 Seed 0/2），VELOX 含 CSV 落盘墙钟耗时仅为 **`96.01 s`（均值 `95.98 s`）**，对应吞吐 **`152,612.40`（均值 `152,656.31`）events/s**。
2. **根本原因 2（次要项，贡献 E3 `+0.50%` / E5 `+0.32%` 差异）—— 事件数量分子口径差异（`test_num_edges` vs 本地基准 TEST 事件数）**：
   - VELOX 吞吐率分子使用的是其自身实际评估边数 `test_num_edges`：**THEIA_E3 = `5,002,043`**（比本地 MSTC-PIDS / ORTHRUS 的 `4,977,126` 多 **`+24,917`**），**THEIA_E5 = `14,652,027`**（比 `14,605,144` 多 **`+46,883`**）。
   - 经逐行比对构图源码并逐文件统计 CSV 行数，**100% 定位到差异源头**：PIDSMaker [build_orthrus_graphs.py](file:///mnt/datadisk/yby/baselines/PIDSMaker/src/preprocessing/build_graph_methods/build_orthrus_graphs.py#L223-L232) 在每日末尾通过 `or last_batch` 将最后一段不足 15 分钟的残余事件刷出为独立时间窗图（E3 三个测试日多出 3 个日末窗：`594 + 1,157 + 23,166 = 24,917` 边；E5 两个测试日多出 2 个日末窗：`19,144 + 27,739 = 46,883` 边），而本地 ORTHRUS/MSTC-PIDS 的 [build_orthrus_graphs.py](file:///tmp/orthrus-mstc-phase2-20261122/src/graph_construction/build_orthrus_graphs.py#L365-L496) 遵循原版 ORTHRUS 逻辑，在每日结束时直接 `temp_list.clear()` 丢弃不足 15 分钟的末尾残窗。这也同步解释了 VELOX 导出节点数略多于参考全集且 100% 包含参考全集的现象（E3 `700,902 vs 699,295`；E5 `749,962 vs 747,452`）。
3. **根本原因 3（微小项，`<0.01%`）—— 浮点舍入顺序**：
   - [orthrus_gnn_training.py](file:///mnt/datadisk/yby/baselines/PIDSMaker/src/detection/training_methods/orthrus_gnn_training.py#L200-L204) 先用**未舍入**的 `t_comp` / `t_wall` 计算 `round(t_num_edges / t, 2)`，再将时间字段四舍五入至 4 位小数写盘，因此用落盘的 4 位小数耗时反除会与存档吞吐产生 `<0.01%` 尾差。
4. **跨系统同口径核查结论（关键投稿合规发现）**：
   - **Native_ORTHRUS（VMO）在 THEIA_E5 上存在完全相同的公式 A vs B/C 混用**：3-seed 耗时为 `1996.91 / 656.19 / 1131.09 s`（均值 `1261.40 s`），归档吞吐率取公式 A `14,161.28 ev/s`，而汇总吞吐公式 B/C 仅为 `11,578.55 ev/s`（Jensen 虚高 `+22.31%`），导致原表出现吞吐比 `11.4×` 与耗时比 `14.0×` 自相矛盾的现象。
   - **四套系统（MSTC-PIDS、ORTHRUS、VELOX、ProvFusion）的推理计时边界互不一致**（详见第 5 节），**不存在严格同口径的端到端推理加速比**；论文 Table 2/3 及正文不得将 MSTC-PIDS 内存流式编码评分耗时与 VELOX 含 CSV 落盘墙钟耗时（或 ORTHRUS 含读盘+SHA-256+fsync、ProvFusion 含 VAL kNN 的耗时）直接宣称为严格端到端加速倍率，只可作为**各自报告计时口径下的参考吞吐对照**并显式注明统计口径与边界差异。

---

## 2. VELOX 源码、运行脚本与计时边界追溯

### 2.1 权威文件清单

| 组件 | 路径与关键行号 | 作用 |
|---|---|---|
| 运行脚本（E3 & 初始框架） | [run_velox_3seed.sh](file:///mnt/datadisk/yby/baselines/velox_artifacts/run_velox_3seed.sh#L90-L106) | 单卡 `CUDA_VISIBLE_DEVICES=1`，`--tuned --seed {0,1,2} --training_loop.run_evaluation=best_epoch` |
| 运行脚本（E5 串行含 RSS） | [run_velox_e5_serial.sh](file:///mnt/datadisk/yby/baselines/velox_artifacts/run_velox_e5_serial.sh#L47-L63) | 串行执行 Seed 0/1/2 并外包 `/usr/bin/time -v` |
| 构图（含日末窗刷出） | [build_orthrus_graphs.py](file:///mnt/datadisk/yby/baselines/PIDSMaker/src/preprocessing/build_graph_methods/build_orthrus_graphs.py#L223-L286) | 10 类 DARPA TC 边过滤 + 15 分钟窗内连续相同操作边融合 + `or last_batch` 日末刷出 |
| 测试推理插桩源码 | [orthrus_gnn_testing.py](file:///mnt/datadisk/yby/baselines/PIDSMaker/src/detection/training_methods/orthrus_gnn_testing.py#L39-L85), [L311-L379](file:///mnt/datadisk/yby/baselines/PIDSMaker/src/detection/training_methods/orthrus_gnn_testing.py#L311-L379) | 分别计时 `compute_sec`（纯 GPU 前向）与 `test_wall_sec`（含 H2D、重索引、D2H、DataFrame 与 CSV 落盘） |
| 吞吐计算与落盘源码 | [orthrus_gnn_training.py](file:///mnt/datadisk/yby/baselines/PIDSMaker/src/detection/training_methods/orthrus_gnn_training.py#L184-L212) | 写入 `THEIA_E{3,5}_seed{0,1,2}_timing.json` |
| 节点级聚合与阈值判定 | [node_evaluation.py](file:///mnt/datadisk/yby/baselines/PIDSMaker/src/detection/evaluation_methods/node_evaluation.py#L13-L77) | 回读 CSV、聚合节点分数并应用 `max_val_loss`（**完全位于 `infer_test_wall_sec` 计时之外**） |
| 超参调优配置 | [velox.yml](file:///mnt/datadisk/yby/baselines/PIDSMaker/config/velox.yml#L66-L106), [theia_e3/tuned_velox.yml](file:///mnt/datadisk/yby/baselines/PIDSMaker/config/tuned_baselines/theia_e3/tuned_velox.yml), [theia_e5/tuned_velox.yml](file:///mnt/datadisk/yby/baselines/PIDSMaker/config/tuned_baselines/theia_e5/tuned_velox.yml) | E3 `node_out_dim=256`，E5 `node_out_dim=64`（解释了为何 E5 纯计算耗时 `0.34 s` 反而快于 E3 `0.44 s`，且推理显存 `2838 MiB` 低于 E3 `5079 MiB`） |
| 3-seed 聚合源码 | [generate_final_comparison.py](file:///mnt/datadisk/yby/mstc/main_comparison/generate_final_comparison.py#L281-L300), [recompute_plan_a_alpha100.py](file:///mnt/datadisk/yby/mstc/paper_plan_a_alpha100/recompute_plan_a_alpha100.py#L983-L996) | 使用 `np.mean(vx_iw)` 与 `np.mean(vx_evw)`（即公式 A） |

### 2.2 VELOX 逐环节计时覆盖核查表

| 推理流程阶段 | 是否包含在 `infer_test_compute_sec` | 是否包含在 `infer_test_wall_sec` | 源码实证与耗时量级 |
|---|:-:|:-:|---|
| PostgreSQL 构图 & W2V 特征化 | 否 | 否 | 独立前置子任务 `build_orthrus_graphs.py` / `embed_edges_feature_word2vec.py` |
| 磁盘加载 `.TemporalData.simple` 至内存 | 否 | 否 | `load_all_datasets(cfg)`（[orthrus_gnn_training.py:L67](file:///mnt/datadisk/yby/baselines/PIDSMaker/src/detection/training_methods/orthrus_gnn_training.py#L67)），E3 约 `3–14 s`，E5 约 **`396–559 s`**（6.6–9.3 分钟） |
| 15 分钟窗 H2D 搬运 `g.to(device)` | 否 | **是** | [orthrus_gnn_testing.py:L319](file:///mnt/datadisk/yby/baselines/PIDSMaker/src/detection/training_methods/orthrus_gnn_testing.py#L319) |
| GPU 图重索引 `GraphReindexer.reindex_graph` | 否 | **是** | [factory.py:L434-L436](file:///mnt/datadisk/yby/baselines/PIDSMaker/src/factory.py#L434-L436)（`batch_loader_factory` 返回整窗单批 `[data]`） |
| 纯 GPU 前向 + 边交叉熵损失计算 | **是** | **是** | [orthrus_gnn_testing.py:L40-L47](file:///mnt/datadisk/yby/baselines/PIDSMaker/src/detection/training_methods/orthrus_gnn_testing.py#L40-L47)（`LinearEncoder` + 2 层 `EdgeMLPDecoder`，无邻域消息传递） |
| CUDA 同步（`torch.cuda.synchronize`） | **是（前后双同步）** | **是（前后双同步）** | `L41/L45`（compute 前后）；`L312/L351`（wall 前后） |
| D2H 拷贝 `.cpu().numpy().tolist()` | 否 | **是** | [orthrus_gnn_testing.py:L49, L60-L63](file:///mnt/datadisk/yby/baselines/PIDSMaker/src/detection/training_methods/orthrus_gnn_testing.py#L49) |
| `pd.DataFrame` 构造 + CSV 写盘 (`to_csv`) | 否 | **是（绝对主导项 >98.7%）** | [orthrus_gnn_testing.py:L65-L84](file:///mnt/datadisk/yby/baselines/PIDSMaker/src/detection/training_methods/orthrus_gnn_testing.py#L65-L84)（E3 写 206 个 CSV；E5 写 177 个 CSV 共 `~775 MiB` 至 NTFS） |
| `g.to("cpu")` & `torch.cuda.empty_cache()` | 否 | **是** | [orthrus_gnn_testing.py:L346-L348](file:///mnt/datadisk/yby/baselines/PIDSMaker/src/detection/training_methods/orthrus_gnn_testing.py#L346-L348) |
| CSV 回读 + 节点聚合 + `max_val_loss` 判决 | 否 | 否 | `node_evaluation.py`，日志实测 E3 `23–24 s`，E5 **`130–219 s`** |

---

## 3. VELOX 逐种子明细表与异常值法医诊断

### 3.1 THEIA_E3 逐种子明细（参考边数 `4,977,126`，VELOX 实际处理边数 `5,002,043`，差值 `+24,917`）

| Seed | Best Ep | 实际边数 $N_{\text{velox}}$ | 纯计算耗时 (s) | 归档纯计算吞吐 (ev/s) | 含落盘 wall 耗时 (s) | 非计算开销占比 | 归档 wall 吞吐 (ev/s) | 反算 wall 吞吐 ($N_{\text{ref}}/t$) | Eval VRAM Alloc / Resv (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 7 | 5,002,043 | 0.4521 | 11,064,051.55 | 35.1719 | 98.71% | 142,216.86 | 141,508.59 | 5,078.61 / 5,120.0 |
| 1 | 7 | 5,002,043 | 0.4360 | 11,471,774.69 | 34.5061 | 98.74% | 144,961.05 | 144,239.02 | 5,078.61 / 5,120.0 |
| 2 | 7 | 5,002,043 | 0.4457 | 11,222,273.85 | 34.7422 | 98.72% | 143,975.95 | 143,258.80 | 5,078.61 / 5,120.0 |
| **3-Seed 均值** | 7 | 5,002,043 | **0.4446** | **11,252,700.03** *(公式 A)* | **34.8067** | 98.72% | **143,717.95** *(公式 A)* | **142,993.19** *(公式 B)* | 5,078.61 / 5,120.0 |

### 3.2 THEIA_E5 逐种子明细（参考边数 `14,605,144`，VELOX 实际处理边数 `14,652,027`，差值 `+46,883`）

| Seed | Best Ep | 实际边数 $N_{\text{velox}}$ | 纯计算耗时 (s) | 归档纯计算吞吐 (ev/s) | 含落盘 wall 耗时 (s) | 非计算开销占比 | 归档 wall 吞吐 (ev/s) | 反算 wall 吞吐 ($N_{\text{ref}}/t$) | I/O 状态 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 7 | 14,652,027 | 0.3507 | 41,781,291.08 | 95.9529 | 99.63% | 152,700.22 | 152,211.60 | 正常（~8.1 MiB/s） |
| **1** | 7 | 14,652,027 | 0.3412 | 42,938,214.64 | **490.2671** | **99.93%** | **29,885.80** | **29,790.18** | **NTFS 写入抖动（1.62 MiB/s，5.11× 异常）** |
| 2 | 7 | 14,652,027 | 0.3387 | 43,260,825.97 | 96.0081 | 99.65% | 152,612.40 | 152,124.08 | 正常（~8.1 MiB/s） |
| **3-Seed 均值** | 7 | 14,652,027 | **0.3435** | **42,660,110.56** *(公式 A)* | **227.4094** *(±227.64)* | 99.85% | **111,732.81** *(公式 A)* | **64,224.02** *(公式 B)* | 含 Seed 1 异常值 |
| **中位数 (Seed 2)** | 7 | 14,652,027 | 0.3412 | 42,938,214.64 | **96.0081** | 99.65% | **152,612.40** | **152,124.08** | 抗异常值稳健指标 |
| **干净双种子 {0, 2}** | 7 | 14,652,027 | 0.3447 | 42,521,058.53 | **95.9805** *(±0.04)* | 99.64% | **152,656.31** | **152,167.83** | 排除 Seed 1 I/O 抖动参考 |

**Seed 1 NTFS/fuseblk I/O 抖动实证（来自文件修改时间戳与日志 [THEIA_E5_seed1.log](file:///mnt/datadisk/yby/baselines/velox_artifacts/logs/THEIA_E5_seed1.log)）**：
- `val/model_epoch_0`（`22:01:05 -> 22:01:38`）：92 个 CSV 共 `204.6 MiB`，耗时 `33.3 s`（`6.14 MiB/s`，正常）。
- `val/model_epoch_1`（`22:02:26 -> 22:02:59`）：92 个 CSV 共 `205.0 MiB`，耗时 `33.2 s`（`6.18 MiB/s`，正常）。
- `val/model_epoch_3`（`22:04:15 -> 22:11:23`）：92 个 CSV 共 `205.6 MiB`，骤降至 **`427.4 s`（`0.48 MiB/s`）**！
- `val/model_epoch_5`（`22:12:35 -> 22:20:41`）：92 个 CSV 共 `206.4 MiB`，骤降至 **`486.3 s`（`0.42 MiB/s`）**！
- `val/model_epoch_7`（`22:21:53 -> 22:25:04`）：92 个 CSV 共 `206.5 MiB`，耗时 **`191.2 s`（`1.08 MiB/s`）**！
- `test/model_epoch_7`（`22:25:42 -> 22:33:41`）：177 个 CSV 共 `773.5 MiB`，耗时 **`478.6 s`（`1.62 MiB/s`）**，全段测试含落盘 `490.2671 s`，但同期 GPU 纯计算仅 `0.3412 s`（与 Seed 0 的 `0.3507 s`、Seed 2 的 `0.3387 s` 完全一致）。

---

## 4. 六类统计量（A–F）逐一复算与归档复现核验

| 统计量类别 | 定义公式 | THEIA_E3 纯计算 (ev/s) | THEIA_E3 含落盘 wall (ev/s) | THEIA_E5 纯计算 (ev/s) | THEIA_E5 含落盘 wall (ev/s) | 是否复现现有归档 |
|---|---|---:|---:|---:|---:|---|
| **归档报告值（Table 2）** | 原归档 JSON/Markdown | `11,252,700.03` | `143,717.95` | `42,660,110.56` | `111,732.81` | **基准对照** |
| **A（VELOX 边数）** | $\frac{1}{3}\sum_{i=0}^{2} \frac{N_{\text{velox}}}{t_i}$ | **`11,252,700.03`** | **`143,717.95`** | **`42,660,110.56`** | **`111,732.81`** | **100% 精确复现（差值 0.00）** |
| **A（参考边数）** | $\frac{1}{3}\sum_{i=0}^{2} \frac{N_{\text{ref}}}{t_i}$ | `11,196,646.29` | `143,002.04` | `42,523,608.70` | `111,375.29` | 差 `-0.50%` (E3) / `-0.32%` (E5) |
| **B = C（VELOX 边数）** | $\frac{\bar{N}_{\text{velox}}}{\bar{t}} = \frac{\sum N_{\text{velox}}}{\sum t_i}$ | `11,250,659.02` | `143,709.06` | `42,650,961.58` | **`64,430.18`** | **E5 汇总口径修正值（与 227.41s 自洽）** |
| **B = C（参考边数）** | $\frac{\bar{N}_{\text{ref}}}{\bar{t}} = \frac{\sum N_{\text{ref}}}{\sum t_i}$ | `11,194,615.38` | `142,993.19` | `42,514,488.65` | **`64,224.02`** *(除四位小数 227.4094 得 `64,224.01`)* | 复现题目中发现的 `64,224.01` |
| **D（单种子耗时混用均值吞吐）** | 核查是否混用单种子 $t$ 与三种子 $\bar{r}$ | 未发生 | 未发生 | 未发生 | 未发生 | 已排除（耗时与吞吐均为 3-seed 均值） |
| **E（事件分子口径）** | $N_{\text{velox}}$ vs $N_{\text{ref}}$ | 差 `+24,917` 边 (`+0.50%`) | 差 `+24,917` 边 (`+0.50%`) | 差 `+46,883` 边 (`+0.32%`) | 差 `+46,883` 边 (`+0.32%`) | **已证实存在**（日末残窗 `or last_batch`） |
| **F（纯 GPU kernel vs 含落盘 wall）** | compute vs wall | `0.4446 s` vs `34.8067 s` (`78.3×`) | CSV 落盘占 `98.7%` | `0.3435 s` vs `227.4094 s` (`662.0×`) | CSV 落盘占 `99.85%` | 原表已分列标注，未混写但边界与他系统不等价 |

**审计判定（关于原归档是否存在统计口径缺陷）**：
- 原归档并非计算程序 bug，但存在**统计量内部不一致缺陷**：在同一数据行中并列报告算术平均耗时 $\bar{t} = 227.41\text{ s}$ 与算术平均吞吐 $\overline{N/t} = 111,733\text{ ev/s}$，导致读者用 `事件数 / 耗时` 验算时出现 `1.73×` 巨大矛盾，且原表在 `ratios` 中用 `161,531 / 111,733 = 1.45×` 与 `227.41 / 90.42 = 2.52×` 呈现自相矛盾的倍率。
- **修正原则（保留原归档值，不直接覆写原始归档）**：
  1. 若报告 3-seed 汇总指标，**必须**采用与总耗时/平均耗时数学自洽的**汇总吞吐率公式 B/C**（$\sum N_i / \sum t_i$）：
     - THEIA_E3 VELOX：compute `0.44 s` / **`11,250,659 ev/s`**（参考边口径 `11,194,615`）；wall `34.81 s` / **`143,709 ev/s`**（参考边口径 `142,993`）。
     - THEIA_E5 VELOX：compute `0.34 s` / **`42,650,962 ev/s`**（参考边口径 `42,514,489`）；wall `227.41 s` / **`64,430 ev/s`**（参考边口径 `64,224`），并**必须**同步在脚注披露 Seed 1 的 NTFS 落盘 I/O 抖动及中位数/无抖动双种子稳健参考（`median 96.01 s / 152,612 ev/s`，`Seed 0/2 mean 95.98 s / 152,656 ev/s`），避免借磁盘异常值夸大 MSTC-PIDS 优势！

---

## 5. 四大系统推理计时范围与同口径可比性审计

| 系统 | 数据源与样本量 | 事件分子 $N$（E3 / E5） | CUDA 同步 | 计时包含范围 | 计时排除范围 | 公式 A vs 公式 B/C（E5 吞吐, ev/s） |
|---|---|---|:-:|---|---|---|
| **MSTC-PIDS (Ours)** | `table2_standardized_benchmark.json`（单次独享子进程，`bs=2048`） | `4,977,126` / `14,605,144`（15-min 融合边） | 是 | 内存取批 + H2D + 多尺度因果历史查询与更新 + 编码器/边分类/诊断语义头前向 + 边级打分 + D2H 至 NumPy | 读盘加载 `compact_test.npz`、TRAIN+VAL 历史重放（`2.71 / 21.15 s`）、`np.savez` 写盘、**Stage-3 CPU `CoAnomalyDetector` 子图验证** | 单次基准：`161,531`（无 A/B 差异；注：3-seed 非独享生产日志均值 `221.29 s`，A=`70,684` / B=`66,000`） |
| **Native_ORTHRUS (VMO)** | `RAW_TEST_SEALED.json`（3-seed 独享进程，`bs=512`） | `4,977,126` / `14,605,144`（15-min 融合边） | 是（每批 `.cpu()` 隐式同步） | **逐窗读盘 `.TemporalData.simple` + 逐窗 SHA-256 哈希校验** + H2D + GraphTransformer/`LastNeighborLoader` 前向更新 + D2H + **`memmap` 写盘 + `os.fsync()`** | TRAIN+VAL 历史重放、CPU 节点聚合与 `max_val` 阈值判定（`postprocess.py`） | **存在显著 Jensen 差异**：`mean(t)=1261.40 s`；**A=`14,161` vs B/C=`11,579`**（`+22.3%`） |
| **VELOX** | `velox_artifacts/exports/*_timing.json`（3-seed 串行单卡） | `5,002,043` / `14,652,027`（含日末残窗） | 是（compute/wall 均前后双同步） | **compute**：仅预载整窗纯 GPU Linear+EdgeMLP 前向；**wall**：H2D + GPU 重索引 + 前向 + D2H + DataFrame + **写 206/177 个明文 CSV 至 NTFS（>98.7% 耗时）** | `load_all_datasets` 读盘（E5 `396–559 s`）、特征化、`node_evaluation.py`（CSV 回读 + 节点聚合 + 阈值判定，E5 `130–219 s`） | **存在严重 Jensen 差异**：wall `mean(t)=227.41 s`；**A=`111,733` vs B/C=`64,430`**（`+73.4%`）；中位数 Seed 2 为 `96.01 s / 152,612` |
| **ProvFusion (Native FP32)** | `provfusion_artifacts/exports/*_timing.json` + `[LP_TIMING]`（3-seed 原生 FP32） | 报告口径用 `4,977,126` / `14,605,144`；实际 DGL 日图边数 `3,471,750` / `11,388,781` | 是 | `embed_sec`（**含 TRAIN+VAL+TEST 三划分双模型嵌入**）+ `lp_infer_test_sec`（仅 TEST）+ `knn_sec`（**含 VAL+TEST GPU kNN，占总推理耗时 77–83%**）+ `agg_sec`（含 VAL+TEST scatter + VAL 校准） | `torch.load` 读盘、中间 `.pt` 写盘、`eval_voting_sec`（7 视图投票与评估，`5.3–83.4 s`） | 3-seed 方差极小（`117.9 / 116.5 / 114.0 s`）：A=`125,791` vs B/C=`125,766`（差 `0.02%`） |

### 5.1 同口径比较判定与论文写作红线

1. **严格同口径配对数量 = 0**：上述四个系统均未在完全一致的端到端推理边界上计时。
   - **禁止**将 MSTC-PIDS 的内存流式 GPU 编码打分耗时（`22.54 s / 90.42 s`，不含磁盘 I/O 与 CPU Stage-3 `CoAnomalyDetector`）与其他系统包含磁盘写盘/SHA-256 校验（ORTHRUS）、NTFS CSV 落盘（VELOX wall，且 E5 Seed 1 发生 5.1× 磁盘抖动）或包含 VAL kNN（ProvFusion）的耗时直接宣称为「严格同口径端到端加速倍率」。
   - **禁止**使用受 Seed 1 I/O 抖动拉低后的 VELOX E5 wall 汇总吞吐（`64,430 ev/s`）来宣称「MSTC-PIDS 比 VELOX 快 `2.5×`」，因为在无磁盘抖动的 Seed 0/2 上，VELOX 含 CSV 落盘 wall 耗时仅为 `95.98 s`（`152,656 ev/s`），与 MSTC-PIDS 内存打分耗时（`90.42 s / 161,531 ev/s`）几乎相当，且 VELOX 纯 GPU 前向仅 `0.34 s`（无消息传递 MLP）。
2. **允许的学术表述**：
   - 显存（GPU Peak Allocated / Reserved VRAM）在单卡 RTX 4090 上均为 PyTorch `torch.cuda.max_memory_allocated` / `max_memory_reserved` 精确测量值，**支持严格的跨系统定量压缩倍率比较**（如 E5 Eval Alloc：`1166.60 MiB` vs ProvFusion `13051.82 MiB` = `11.19×`，vs ORTHRUS `4033.33 MiB` = `3.46×`，vs VELOX `2838.47 MiB` = `2.43×`）。
   - 推理耗时与吞吐率须统一采用**汇总口径公式 B/C（$\sum N / \sum t$）**以保证表内「耗时」与「吞吐」数学自洽，且**仅作为各自测量边界下的报告吞吐参考（reported-scope throughput）**呈现，并在表注中逐一列出四套系统的计时边界与 VELOX E5 Seed 1 I/O 抖动情况。
   - 对 Figure 2 的直接影响：鉴于四套系统推理计时边界不一致且 VELOX E5 wall 存在 5.1× 磁盘 I/O 异常值，**Figure 2 必须取消以吞吐率编码的气泡/光环面积（halo scaling）**，避免将非同口径且受 I/O 抖动影响的吞吐数值编码进定量视觉通道。
