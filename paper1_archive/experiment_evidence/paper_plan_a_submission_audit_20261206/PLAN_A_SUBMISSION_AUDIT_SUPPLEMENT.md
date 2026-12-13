# MSTC-PIDS Plan A 投稿前专项数据终校与图 2 修复汇总报告（Supplement）

- **审计日期**：2026-12-06
- **锁定主实验方案**：Plan A（`alpha = 1.00`，Protocol 1 `train_only`，`type_ls = 0.0`）
- **正式代码仓库（只读未改动）**：`/tmp/orthrus-mstc-phase2-20261122/`（分支 `paper/mstc-pids-final-20261201`，HEAD `e21967809ca71876a85bf0d681cd48c72f8a0a32`）
- **Plan A 正式归档（只读未改动）**：`/mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/`
- **独立输出目录**：`/mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/`

## 三项专项任务最终状态总览

| 任务编号 | 任务名称 | 最终状态 | 核心结论摘要 |
|---|---|---|---|
| **任务一** | VELOX 推理吞吐率与计时口径专项审计 | **`PASS`** | 100% 定位并程序复现了 E5 wall 吞吐率 `111,732.81` vs `64,224.01 ev/s` 差异的三重根源（主因：Formula A `mean(N/t_i)` 在 Seed 1 发生 5.11× NTFS/fuseblk 写盘停顿下由 Jensen 不等式产生 +73.42% 膨胀；次因：VELOX 边数包含日末残余时间窗 `+24,917/+46,883`；微因：未四舍五入浮点耗时求率）。同时揭露 ORTHRUS E5 亦存在 +22.31% Jensen 膨胀，且 4 系统间**无任何严格同口径端到端推理配对**。 |
| **任务二** | Figure 2 显存单位修复、KAIROS 核查与科研绘图验收 | **`PASS`** | 全面修复 `/1000.0` 错误换算与 `GB/GiB` 混用，重算全部散点横坐标为严格二进制 `GiB`（`1 GiB = 1,024 MiB`），取消跨口径吞吐率气泡编码，移出未经本地实测的 KAIROS 定量散点与 OOM 宣称，明示 Best-Seed 与 3-Seed Mean Pareto 前沿差异；导出可编辑矢量 PDF/SVG 及 600 dpi PNG，通过程序 QA 与两轮人工视觉检查。 |
| **任务三** | 宿主峰值 RSS 原始记录追溯与补测方案 | **`PARTIAL`** | 成功从原始 JSON 归档中**新找回** MSTC-PIDS E3/E5 全部 3 种子 + 标准化基准的真实内核峰值 `ru_maxrss`（E3 `5.23–5.46 GiB`、E5 `9.95–10.02 GiB`），以及 ORTHRUS E3 Seed 0 的 10 s 周期采样下界（推理 `≥ 4.03 GiB`、训练 `≥ 4.73 GiB`）；核实了 VELOX E5 S0–S2（均值 `43.50 GiB`）与 ProvFusion E5 S1–S2（均值 `23.14 GiB`）。其余历史未采集项（ORTHRUS E3 S1–S2 / E5 S0–S2、VELOX E3 S0–S2、ProvFusion E3 S0–S2 / E5 S0、MSTC-PIDS 离线 Stage-3）如实标记 **`NOT_RECORDED`**，不予估算或伪造，并已提供独立标准化纯推理 RSS 补测方案，因此按实定性为 **`PARTIAL`**。 |

---

## A. Figure 2 修复结果

详细 QA 报告见 `FIGURE2_QA_REPORT_ZH.md`，绘图脚本与核实源数据见 `generate_figure2_verified.py` 与 `figure2_verified_source_data.csv`。

### A.1 修复前后数值与单位对照（严格二进制 `1 GiB = 1,024 MiB`）

| 数据集 | 方法 | 原始 Alloc (MiB) | 修复前横坐标 (`/1000`, 错标 GB) | **修复后横坐标 (`GiB`)** | 原始 Resv (MiB) | 修复前 Resv (`/1000`) | **修复后 Resv (`GiB`)** | Best MCC (Seed) | 3-Seed Mean MCC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| THEIA_E3 | **MSTC-PIDS** | 866.55 | 0.87 GB (`0.8666`) | **0.85 GiB (`0.8462`)** | 902.00 | 0.90 GB (`0.9020`) | **0.88 GiB (`0.8809`)** | **0.3590** (S2) | **0.2301** |
| THEIA_E3 | ORTHRUS | 2,674.39 | 2.67 GB (`2.6744`) | **2.61 GiB (`2.6117`)** | 7,918.00 | 7.92 GB (`7.9180`) | **7.73 GiB (`7.7324`)** | 0.1340 (S2) | 0.1281 |
| THEIA_E3 | VELOX | 5,078.61 | 5.08 GB (`5.0786`) | **4.96 GiB (`4.9596`)** | 5,120.00 | *(原图未标)* | **5.00 GiB (`5.0000`)** | 0.0679 (S2) | 0.0226 |
| THEIA_E3 | ProvFusion | 4,128.19 | 4.13 GB (`4.1282`) | **4.03 GiB (`4.0314`)** | 6,294.00 | 6.29 GB (`6.2940`) | **6.15 GiB (`6.1465`)** | 0.7393 (S2) | 0.7070 |
| THEIA_E5 | **MSTC-PIDS** | 1,166.60 | 1.17 GB (`1.1666`) | **1.14 GiB (`1.1393`)** | 1,182.00 | 1.18 GB (`1.1820`) | **1.15 GiB (`1.1543`)** | **0.2408** (S0) | **0.0802** |
| THEIA_E5 | ORTHRUS | 4,033.33 | 4.03 GB (`4.0333`) | **3.94 GiB (`3.9388`)** | 11,640.00 | 11.64 GB (`11.6400`) | **11.37 GiB (`11.3672`)** | 0.0802 (S0) | 0.0267 |
| THEIA_E5 | VELOX | 2,838.47 | 2.84 GB (`2.8385`) | **2.77 GiB (`2.7719`)** | 2,892.00 | *(原图未标)* | **2.82 GiB (`2.8242`)** | 0.1702 (S1) | 0.1179 |
| THEIA_E5 | ProvFusion | 13,051.82 | 13.05 GB (`13.0518`) | **12.75 GiB (`12.7459`)** | 20,376.00 | 20.38 GB (`20.3760`) | **19.90 GiB (`19.8984`)** | 0.3310 (S0) | 0.1103 |

- **RTX 4090 参考线**：统一为 `24 GiB`；横轴标题统一为 `Peak Evaluation GPU Memory Allocated (GiB, log scale)`。
- **吞吐率气泡编码**：因 4 系统计时范围不一致及 VELOX E5 Seed 1 写盘异常，已彻底取消 `halo_s` 吞吐率气泡面积编码。

### A.2 图形与源数据文件路径

- 矢量 PDF：`/mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/Figure2_Pareto_PlanA_Final.pdf`（Type-42 嵌入 TrueType 字体）
- 矢量 SVG：`/mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/Figure2_Pareto_PlanA_Final.svg`（63 个可编辑 `<text>` 节点，零独立 `GB`、零 `OOM`、零 `Accuracy`）
- 600 dpi PNG：`/mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/Figure2_Pareto_PlanA_Final.png`（`4500 × 2430 px`，`600.0 × 600.0 DPI`）
- 源数据 CSV：`/mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/figure2_verified_source_data.csv`
- 绘图脚本：`/mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/generate_figure2_verified.py`

### A.3 Pareto Frontier 统计口径

严格隔离 Best-Seed MCC 与 3-Seed Mean MCC，**不混合构建**：
- **Best-Seed Pareto Frontier（图中虚线并明示于图例）**：
  - THEIA_E3：`MSTC-PIDS (0.85 GiB, 0.3590)` → `ProvFusion (4.03 GiB, 0.7393)`
  - THEIA_E5：`MSTC-PIDS (1.14 GiB, 0.2408)` → `ProvFusion (12.75 GiB, 0.3310)`
- **3-Seed Mean Pareto Frontier（图注明确补充）**：
  - THEIA_E3：`MSTC-PIDS (0.85 GiB, 0.2301)` → `ProvFusion (4.03 GiB, 0.7070)`
  - THEIA_E5：**`MSTC-PIDS (1.14 GiB, 0.0802)` → `VELOX (2.77 GiB, 0.1179)`**（在 3 种子平均 MCC 上，VELOX 严格支配 ProvFusion `12.75 GiB, 0.1103`）。

### A.4 KAIROS 外部数据处理结果

- **核查事实**：本地从未在 RTX 4090 上运行 KAIROS，无本地 OOM 日志；PIDSMaker 文献中的 `~29 GB` 源自高端服务器（A100/GA100 80 GB），虽然源码 `orthrus_gnn_testing.py:325` 内部按 `/ (1024**3)` 计算，但论文文本标注为 `GB` 且无法确认逐数据集（E3 vs E5）及精确测量边界。
- **处理决策**：按 Section 5.5 要求**移出 Figure 2 定量散点对比**，删除 `KAIROS† 29 GB (OOM)` 标记与本地 OOM 描述，不改写为 `29 GiB`，不虚构坐标；仅在图注保留客观定性排除声明。

---

## B. VELOX 吞吐率审计结果

详细逐种子审计与源码行号证据见 `VELOX_TIMING_AUDIT_ZH.md`、`velox_per_seed_timing.csv`、`verified_throughput_comparison.json` 及 `throughput_recalculation.py`。

### B.1 E3 / E5 逐种子原始耗时与吞吐率明细

| 数据集 | Seed | 有效边数 `N_velox` *(参考边数 `N_ref`)* | 纯 GPU 前向 `t_comp` (s) | 含落盘 `t_wall` (s) | 非计算/I/O 占比 | 归档纯计算率 (ev/s) | 归档 wall 率 (ev/s) | I/O 异常标注 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| THEIA_E3 | 0 | 5,002,043 *(4,977,126)* | 0.4521 | 35.1719 | 98.71% | 11,064,051.55 | 142,216.86 | 正常 |
| THEIA_E3 | 1 | 5,002,043 *(4,977,126)* | 0.4360 | 34.5061 | 98.74% | 11,471,774.69 | 144,961.05 | 正常 |
| THEIA_E3 | 2 | 5,002,043 *(4,977,126)* | 0.4457 | 34.7422 | 98.72% | 11,222,273.85 | 143,975.95 | 正常 |
| THEIA_E5 | 0 | 14,652,027 *(14,605,144)* | 0.3507 | 95.9529 | 99.63% | 41,781,291.08 | 152,700.22 | 正常 (~8.1 MiB/s 写盘) |
| **THEIA_E5** | **1** | 14,652,027 *(14,605,144)* | **0.3412** | **490.2671** | **99.93%** | **42,938,214.64** | **29,885.80** | **5.11× NTFS/fuseblk 写盘停顿 (1.62 MiB/s)** |
| THEIA_E5 | 2 | 14,652,027 *(14,605,144)* | 0.3387 | 96.0081 | 99.65% | 43,260,825.97 | 152,612.40 | 正常 (~8.1 MiB/s 写盘) |

> 注：经源码核查（`orthrus_gnn_testing.py:322,337`），VELOX 纯 GPU 前向与 wall 计时前后均正确调用了 `torch.cuda.synchronize()`。E5 计算快于 E3（0.34 s vs 0.44 s）且显存更小（2.77 vs 4.96 GiB），系 `tuned_velox.yml` 在 E5 使用 `node_out_dim = 64`、E3 使用 `node_out_dim = 256` 所致。

### B.2 完整数值复算与归档差异的三重根本原因

| 数据集 | 指标 | 归档值 (Formula A `mean(N_velox/t_i)`) | 汇总率 Formula B = C (`sum(N_velox)/sum(t_i)`) | 参考边汇总率 (`sum(N_ref)/sum(t_i)`) | 3-Seed 中位数率 | 剔除 Seed 1 停顿后 S0/S2 均值 | Formula A / B 膨胀比 |
|---|---|---:|---:|---:|---:|---:|---:|
| THEIA_E3 | 纯计算 (ev/s) | **11,252,700.03** | 11,250,659.02 | 11,194,615.38 | 11,222,273.85 | — | +0.02% |
| THEIA_E3 | 含落盘 wall (ev/s) | **143,717.95** | 143,709.06 | 142,993.19 | 143,975.95 | — | +0.01% |
| THEIA_E5 | 纯计算 (ev/s) | **42,660,110.56** | 42,650,961.58 | 42,514,488.65 | 42,938,214.64 | — | +0.02% |
| **THEIA_E5** | **含落盘 wall (ev/s)** | **111,732.81** | **64,430.18** | **64,224.02** *(用四舍五入 227.4094 得 64,224.01)* | **152,612.40** *(96.01 s)* | **152,656.31** *(95.98 s)* | **+73.42%** |

**差异根本原因（100% 精确闭环，无未解残差）**：
1. **主因（+73.42%，Jensen 不等式 + Seed 1 NTFS 写盘停顿）**：聚合代码 `generate_final_comparison.py:293-295` 同时报告了耗时算术均值 `mean(t_i) = 227.4094 s` 与 **Formula A** 逐种子吞吐率算术均值 `mean(N_velox / t_i) = (152700.22 + 29885.80 + 152612.40) / 3 = 111,732.81 ev/s`。由于 `f(t) = N/t` 为严格凸函数，Seed 1 在 NTFS/fuseblk 分区写 177 个 CSV（773.5 MiB）时发生 5.11× 磁盘停顿（1.62 MiB/s vs 正常 ~8.1 MiB/s），导致 `mean(N/t_i)` 远高于物理一致的汇总吞吐率 `sum(N)/sum(t) = 64,430.18 ev/s`。
2. **次因（+0.50% E3 / +0.32% E5，事件数分子不同）**：PIDSMaker `build_orthrus_graphs.py:227-230`（`or last_batch`）保留了每日末尾不足 15 分钟的残余时间窗（E3 多 3 窗 `+24,917` 条边得 `5,002,043`；E5 多 2 窗 `+46,883` 条边得 `14,652,027`），而本地 MSTC-PIDS / ORTHRUS 构图脚本丢弃了这些末尾残余窗（`4,977,126` / `14,605,144`）。
3. **微因（< 0.01%）**：`orthrus_gnn_training.py:200-204` 先用未四舍五入的浮点时间计算吞吐率，再将 `t` 四舍五入至 4 位小数保存。
4. **连带发现（Native_ORTHRUS E5）**：Native_ORTHRUS E5 3 种子耗时为 `1996.91 / 656.19 / 1131.09 s`（均值 `1261.40 s`），归档 Formula A 吞吐率 `14,161.28 ev/s` 同样较 Formula B/C 汇总吞吐率 `11,578.55 ev/s` 存在 **+22.31% Jensen 膨胀**，建议一并在表 3 统一改为 Formula B/C。

### B.3 四系统计时边界与仍无法消除的问题

- **计时边界差异（4 系统间严格同口径端到端配对数为 0）**：
  - **MSTC-PIDS**：内存驻留 GPU 流式推理（`bs=2048`）+ 因果历史更新 + D2H；**不含**磁盘加载、TRAIN/VAL 历史回放（E3 `2.71 s` / E5 `21.15 s`）、`np.savez` 落盘及离线 CPU Stage-3 `CoAnomalyDetector`。
  - **Native_ORTHRUS**：逐窗磁盘读取 + SHA-256 校验 + GPU 流式推理（`bs=512`）+ memmap 落盘 + `os.fsync()`；**不含**回放与 `postprocess.py`。
  - **VELOX**：`compute` 仅含纯 GPU Linear+MLP 前向；`wall` 含 H2D + 重索引 + 前向 + D2H + DataFrame 组装 + 206/177 个 NTFS CSV 落盘（占 98.7%–99.9%）；**不含** `load_all_datasets`（E5 `396–559 s`）与 `node_evaluation.py`（E5 `130–219 s`）。
  - **ProvFusion**：`embed_sec`（含 TRAIN+VAL+TEST）+ `lp_infer_test_sec`（仅 TEST）+ `knn_sec`（含 VAL+TEST，占 77%–83%）+ `agg_sec`（含 VAL+TEST）；**不含**磁盘加载/落盘与 `eval_voting_sec`，且分子按原始事件数（`4.98M/14.61M`）而实际 DGL 日图边数为 `3.47M / 11.39M`。
- **仍无法解释的问题**：**无未解数值残差**（VELOX 差异已 100% 闭环解释；唯一属于外部系统宿主机因素的是 Seed 1 执行期间 NTFS/fuseblk 写盘骤降至 `0.42–1.62 MiB/s` 的内核/宿主机 I/O 争用具体外部进程，历史未留 `iostat` 日志，但已通过 CSV 文件 `mtime` 与逐 epoch 写入速率证实确系磁盘 I/O 停顿而非 GPU 计算异常）。

---

## C. 宿主 RSS 核查结果

详细审计见 `HOST_RSS_AUDIT_ZH.md`、`host_rss_verified.csv`、`host_rss_missing_records.json` 与补测方案 `HOST_RSS_BENCHMARK_PLAN_ZH.md`。

1. **已核实的既有记录（`/usr/bin/time -v` 全进程生命周期 `ru_maxrss`）**：
   - **VELOX THEIA_E5**：Seed 0 `45,895,692 KiB`（`43.77 GiB`）、Seed 1 `45,625,036 KiB`（`43.51 GiB`）、Seed 2 `45,309,436 KiB`（`43.21 GiB`）；3 种子均值 **`43.50 GiB`**（最大 `43.77 GiB`），不含外部 `/dev/shm` PostgreSQL 17 守护进程。
   - **ProvFusion THEIA_E5**：Seed 1 `24,256,216 KiB`（`23.13 GiB`）、Seed 2 `24,277,128 KiB`（`23.15 GiB`）；2 种子均值 **`23.14 GiB`**（最大 `23.15 GiB`），为 `wait4` 单子进程最大 RSS，未累加 4 个 DataLoader worker 并发占用。
2. **新找回的历史原始记录**：
   - **MSTC-PIDS THEIA_E3 & THEIA_E5 完整真实内核峰值 `ru_maxrss`**（`run_mstc_phase2_semantic.py:118` 单进程 `resource.getrusage(RUSAGE_SELF).ru_maxrss / 1024.0`，零子进程）：
     - **THEIA_E3**：标准化基准独立训练 `3.66 GiB` / 独立评估 **`5.23 GiB`**；生产 Seed 0 独立训练 `3.77 GiB` / 独立评估 `5.26 GiB`；生产 Seed 1/2 同进程全生命周期（Train+Eval）`5.46 GiB` / `5.39 GiB`（S1–S2 均值 **`5.43 GiB`**，3 种子评估/全周期均值 `5.37 GiB`）。
     - **THEIA_E5**：标准化基准独立训练 `6.58 GiB` / 独立评估 **`10.02 GiB`**；生产 Seed 0 独立训练 `6.61 GiB` / 独立评估 `10.01 GiB`；生产 Seed 1/2 同进程全生命周期（Train+Eval）`9.95 GiB` / `9.95 GiB`（S1–S2 均值 **`9.95 GiB`**，3 种子评估/全周期均值 `9.97 GiB`）。
   - **Native_ORTHRUS THEIA_E3 Seed 0 周期采样下界**（`train_resources.jsonl` 90 点与 `selected_inference_resources.jsonl` 22 点，约 10 s 轮询 `/proc/<pid>/status` `VmRSS`）：训练 `≥ 4.73 GiB`，验证复现 + 测试推理 `≥ 4.03 GiB`（**仅下界，严禁混入 `ru_maxrss`**）。
3. **无法补全的记录（`NOT_RECORDED`，表 3 一律建议填 `—`）**：
   - ORTHRUS E3 Seed 1/2、ORTHRUS E5 Seed 0/1/2；VELOX E3 Seed 0/1/2；ProvFusion E3 Seed 0/1/2、ProvFusion E5 Seed 0；MSTC-PIDS 独立离线 CPU Stage-3 `CoAnomalyDetector` 脚本进程。
4. **独立补测必要性判断**：对当前投稿为**非阻塞可选项**（核心大规模数据集 THEIA_E5 已具备 MSTC-PIDS `9.95–10.02 GiB` vs ProvFusion `23.14 GiB` vs VELOX `43.50 GiB` 的三方内核 `ru_maxrss` 实测）。若后续审稿要求四系统 E3/E5 全满格同口径推理 RSS，可按 `HOST_RSS_BENCHMARK_PLAN_ZH.md` 复用冻结权重执行独立纯推理补测，并**严格与历史全生命周期 RSS 分列展示**。

---

## D. 论文数据更新建议（仅提供表 3 建议更新数值，不修改论文正文）

### D.1 建议更新的表 3 效率与资源汇总行（统一二进制 `GiB` + 统一 Formula B/C 汇总吞吐率）

> 注：所有显存同时列出 `GiB`（`MiB / 1024`，保留 2 位小数）与原始 `MiB`；吞吐率主列统一改为**与报告平均耗时自洽的 Formula B/C 汇总吞吐率** `sum(N) / sum(t) = mean(N) / mean(t)`，原归档 Formula A 值在括号或脚注说明，不直接覆盖原归档文件。

| 数据集 | 方法 | 推理耗时 (s) | 建议报告吞吐率 — Formula B/C (ev/s) *(原归档 Formula A)* | 推理 Peak VRAM Alloc (`GiB` / MiB) | 推理 Peak VRAM Resv (`GiB` / MiB) | 训练 Peak VRAM Alloc (`GiB` / MiB) | 宿主峰值 RSS (`GiB`, `ru_maxrss`) | 计时与内存口径标识 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **THEIA_E3** | **MSTC-PIDS** | **22.54** *(std)* | **220,773** *(std, 1-run)* | **0.85** *(866.55)* | **0.88** *(902)* | **0.88** *(901.44)* | **5.23** *(eval)* / **5.43** *(full S1–S2)* | 内存驻留 GPU 流式评分；不含回放 (`2.71 s`)、落盘与离线 Stage-3 |
| **THEIA_E3** | ORTHRUS | **154.23** *(3-seed)* | **32,271** *(归档 32,271)* | **2.61** *(2,674.39)* | **7.73** *(7,918)* | **2.26** *(2,310.71)* | **—** *(S0 10s采样≥4.03)* | 含磁盘读+SHA-256+GPU流式+memmap+`fsync` |
| **THEIA_E3** | VELOX (compute) | **0.44** *(3-seed)* | **11,250,659** *(归档 11,252,700)* | **4.96** *(5,078.61)* | **5.00** *(5,120)* | **1.02** *(1,040.45)* | **—** | 仅纯 GPU Linear+MLP 前向；边数 `5,002,043` |
| **THEIA_E3** | VELOX (wall) | **34.81** *(3-seed)* | **143,709** *(归档 143,718)* | **4.96** *(5,078.61)* | **5.00** *(5,120)* | **1.02** *(1,040.45)* | **—** | 含 H2D+前向+D2H+206 CSV 落盘 (>98.7%)；不含加载与 `node_eval` |
| **THEIA_E3** | ProvFusion *(Group B)* | **44.91** *(3-seed)* | **110,831** *(raw)* / **77,309** *(DGL)* | **4.03** *(4,128.19)* | **6.15** *(6,294)* | **4.03** *(4,128.19)* | **—** | 含全量 `embed` + TEST LP + VAL/TEST `kNN` (77–83%) + `agg` |
| **THEIA_E5** | **MSTC-PIDS** | **90.42** *(std)* | **161,531** *(std, 1-run)* | **1.14** *(1,166.60)* | **1.15** *(1,182)* | **1.59** *(1,623.85)* | **10.02** *(eval)* / **9.95** *(full S1–S2)* | 内存驻留 GPU 流式评分；不含回放 (`21.15 s`)、落盘与离线 Stage-3 |
| **THEIA_E5** | ORTHRUS | **1,261.40** *(3-seed)* | **11,579** *(原归档 A: 14,161)* | **3.94** *(4,033.33)* | **11.37** *(11,640)* | **4.05** *(4,148.86)* | **—** | 含磁盘读+SHA-256+GPU流式+memmap+`fsync`（种子方差大） |
| **THEIA_E5** | VELOX (compute) | **0.34** *(3-seed)* | **42,650,962** *(归档 42,660,111)* | **2.77** *(2,838.47)* | **2.82** *(2,892)* | **1.95** *(2,001.89)* | **43.50** *(mean, n=3; max 43.77)* | 仅纯 GPU 前向 (`node_out_dim=64`)；RSS 为全生命周期不含 Postgres |
| **THEIA_E5** | VELOX (wall) | **227.41** *(mean)* / **96.01** *(med)* | **64,430** *(pooled)* / **152,612** *(med)* *(原归档 A: 111,733)* | **2.77** *(2,838.47)* | **2.82** *(2,892)* | **1.95** *(2,001.89)* | **43.50** *(mean, n=3; max 43.77)* | **Seed 1 存在 5.11× NTFS 写盘停顿 (`490.27 s`)**；清洁种子 S0/S2 均值 `95.98 s` (`152,656 ev/s`) |
| **THEIA_E5** | ProvFusion *(Group B)* | **116.13** *(3-seed)* | **125,766** *(raw)* / **98,070** *(DGL)* | **12.75** *(13,051.82)* | **19.90** *(20,376)* | **12.75** *(13,051.82)* | **23.14** *(mean, S1–S2; S0 `—`)* | 含全量 `embed` + TEST LP + VAL/TEST `kNN` + `agg`；RSS 为单进程最大 |

### D.2 允许的倍率比较 vs 禁止的倍率宣称

- **允许进行的严格同口径倍率比较（强烈推荐作为论文核心定量卖点）**：
  1. **峰值 GPU 显存压缩倍率**（全部基于 `torch.cuda.max_memory_allocated` / `max_memory_reserved`）：
     - THEIA_E5 推理 Alloc：MSTC-PIDS 较 ProvFusion 降低 **`11.19×`**、较 ORTHRUS 降低 **`3.46×`**、较 VELOX 降低 **`2.43×`**；
     - THEIA_E5 推理 Resv：MSTC-PIDS 较 ProvFusion 降低 **`17.24×`**、较 ORTHRUS 降低 **`9.85×`**、较 VELOX 降低 **`2.45×`**；
     - THEIA_E3 推理 Alloc：MSTC-PIDS 较 VELOX 降低 **`5.86×`**、较 ProvFusion 降低 **`4.76×`**、较 ORTHRUS 降低 **`3.09×`**。
  2. **THEIA_E5 宿主峰值 RSS 对比（须附注口径说明）**：
     - 全生命周期 `ru_maxrss`：MSTC-PIDS（`9.95 GiB` S1–S2 同进程全周期 / `10.02 GiB` 独立评估）显著低于 ProvFusion（`23.14 GiB`，约 **`2.33×`**）与 VELOX（`43.50 GiB`，约 **`4.37×`**，且 VELOX 未计入 `/dev/shm` Postgres）。
  3. **MSTC-PIDS 内部单槽同口径对比**：`table2_standardized_benchmark.json` 中 5 个模型（MSTC vs GraphSAGE / GATv2 / GraphTransformer / w/o SemHead）处于严格同一流水线与硬件槽位，可自由计算精确吞吐率与显存倍率。
- **严禁直接宣称为“严格端到端加速倍率”的比较**：
  - 严禁将 MSTC-PIDS 内存驻留 GPU 流式评分速度（`220.8k / 161.5k ev/s`）直接除以 Native_ORTHRUS 含磁盘读+SHA-256+`fsync` 耗时（宣称 `6.84× / 11.41×` 或 `13.95×` 严格加速）、除以 VELOX E5 受 Seed 1 写盘停顿污染的 wall 均值（宣称 `2.51×` 严格加速），或除以 ProvFusion 含 TRAIN+VAL 重叠阶段的耗时（宣称 `1.99× / 1.28×` 严格加速）。
  - 正确写法：在表 3 与正文中仅作为**各自原生报告口径下的推理吞吐率对照（reported native-scope throughput）**呈现，并在表注中逐系统披露计时边界与 VELOX E5 Seed 1 写盘异常（同时报告 pooled `64.4k ev/s` 与 median/clean `152.6k ev/s`）。

---

## E. 完整性检查与输出文件 SHA-256 清单

### E.1 全局红线完整性核验

| 检查项 | 核验结果 | 实测证据 |
|---|---|---|
| 正式源码保持不变 | **PASS** | `git -C /tmp/orthrus-mstc-phase2-20261122 diff --stat` 为空 |
| Git 状态与提交保持不变 | **PASS** | 分支 `paper/mstc-pids-final-20261201`，HEAD `e21967809ca71876a85bf0d681cd48c72f8a0a32`，仅含任务前已有的 `?? analyses/paper_figures/.qa/` |
| 正式归档与配置保持不变 | **PASS** | `generate_plan_a_figures.py`、`FINAL_TABLES_PLAN_A.{md,tex}`、`plan_a_alpha100_all_tables.json`、`FROZEN_FRAMEWORK_SPEC_PLAN_A.json`、`table2_standardized_benchmark.json`、`local_3seed_metrics.json`、`final_unified_comparison.json` 等全部受保护文件 `mtime` 均为 2026-11-24 至 2026-12-01，零改动 |
| 未重新训练模型、未运行额外 GPU 实验 | **PASS** | 全部脚本均以 `CUDA_VISIBLE_DEVICES=""` 纯 CPU 只读方式执行 |
| 主实验未混入旧版 `alpha = 1.05` 数据 | **PASS** | `generate_figure2_verified.py` 断言锁定 Plan A `alpha = 1.00` 锚点（E3 Best `0.3590` / Mean `0.2301`；E5 Best `0.2408` / Mean `0.0802`） |
| 所有新增数值可追溯至原始文件/公式 | **PASS** | 所有吞吐率、显存、RSS 数值均由脚本直接解析原始 JSON / `/usr/bin/time -v` / `.jsonl` 文件并附精确路径 |
| 所有无法核实/未采集数据明确标记 | **PASS** | 缺失宿主 RSS 一律标记 `NOT_RECORDED`（表 3 建议 `—`）；KAIROS 外部数据已移出定量散点；未做任何估算或伪造 |

### E.2 已生成交付文件 SHA-256 校验清单

以下为 `/mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/` 目录内已生成的全部 14 项专项产物（本汇总文档 `PLAN_A_SUBMISSION_AUDIT_SUPPLEMENT.md` 本身写入后将于最终回复中一并附校验值）：

| 文件名 | 大小 (Bytes) | SHA-256 校验和 |
|---|---:|---|
| `VELOX_TIMING_AUDIT_ZH.md` | 22,402 | `0054e2f76474497d5e44614d9534654c94c3a4650642fc9b457948bf41e5246f` |
| `velox_per_seed_timing.csv` | 2,146 | `8becf5b5f633a9784b3e9026bf08b408b1171b002957efb98cf13ad838bbfd31` |
| `verified_throughput_comparison.json` | 49,184 | `876debdbfdd52e3b0a56ffefd2df814b62fe222ce19b248f19d6cb3ccee2a71f` |
| `throughput_recalculation.py` | 31,712 | `4ee8627169ccff3b6831a28b10039a8d6799d5dcd49473dca36f9decb4876a91` |
| `Figure2_Pareto_PlanA_Final.pdf` | 34,313 | `9687c7fe55b75321966226e30812e32d6c79f5bcedc06a4051c2f6f4081bb996` |
| `Figure2_Pareto_PlanA_Final.svg` | 40,142 | `e1192d3d290c382090fb5c79feace9e4188dd9ba4b52c6ac7a4352bc26f9e994` |
| `Figure2_Pareto_PlanA_Final.png` | 883,841 | `04d011d498e8bb3591ce949cdba107b7410d0873af1a7f99563757ca26f85083` |
| `figure2_verified_source_data.csv` | 2,110 | `9642c781fd9d82e33da9e8bda033d0746f9f1d58590b7904de4e668352d6c28b` |
| `generate_figure2_verified.py` | 28,438 | `42326793b474bc9d2a5935c40d9ba25cb3d5fb59b981ce3630d5cce78bfbbd65` |
| `FIGURE2_QA_REPORT_ZH.md` | 11,856 | `85834260f972319248d56d4154337eba2d1ac24492ab4e12050b5c82969cfd82` |
| `HOST_RSS_AUDIT_ZH.md` | 20,096 | `c80c350c0208c16c1fcddb307da501751c6cdbb444bf9235a7dca415b781bf0d` |
| `host_rss_verified.csv` | 13,253 | `f1b4b4ed9e066933dac1bef391e7da5c8f4a6ce14bdf9a185fe3790235192ec3` |
| `host_rss_missing_records.json` | 5,452 | `316c05e706ca428e4a1054faa5aabdacc29c4ad9f9a397599df5d6985b5d6fce` |
| `HOST_RSS_BENCHMARK_PLAN_ZH.md` | 7,038 | `57ff7d7ddac83776103f33441c092a6eeb6bb70eac2305f728a85d60d2a20e44` |
