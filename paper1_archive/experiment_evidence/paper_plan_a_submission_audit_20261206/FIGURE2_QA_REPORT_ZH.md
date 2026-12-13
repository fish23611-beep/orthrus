# Figure 2 显存单位修复、KAIROS 外部数据核查与科研绘图视觉验收报告

- **审计日期**：2026-12-06
- **锁定主实验方案**：Plan A（`alpha = 1.00`，Protocol 1 `train_only`，`type_ls = 0.0`）
- **原始受检脚本（只读，未改动）**：`/mnt/datadisk/yby/mstc/paper_plan_a_alpha100_final/figures/generate_plan_a_figures.py`（`build_fig2`, L310–L490）
- **独立重绘脚本与产物目录**：`/mnt/datadisk/yby/mstc/paper_plan_a_submission_audit_20261206/`
  - 独立绘图脚本：`generate_figure2_verified.py`
  - 核实源数据：`figure2_verified_source_data.csv`
  - 矢量图 PDF：`Figure2_Pareto_PlanA_Final.pdf`
  - 矢量图 SVG：`Figure2_Pareto_PlanA_Final.svg`
  - 高分辨率位图 PNG：`Figure2_Pareto_PlanA_Final.png`（600 dpi）
- **任务结论状态**：**`PASS`**

---

## 1. 原 Figure 2 存在的 5 项科学准确性问题

逐行审计 `generate_plan_a_figures.py:L310-L490` 发现以下必须修复的缺陷：

1. **显存单位换算与标签错误（核心缺陷）**：
   - 脚本在 L359、L363、L368、L372、L377、L386、L390 对 PyTorch `MiB` 显存使用 `/ 1000.0` 转换，并将横轴标注为 `Peak Eval GPU Memory Alloc (GB, log scale; 1 GB = 1,000 MiB)`，同时在 E5 VELOX 标注中混用二进制 `43.8 GiB RAM`（此前审计 M-4 亦指出单位混用）。
   - 该错误导致全部 4 个本地系统的横坐标及 Allocated / Reserved 文本标注均系统性高估 **+2.40%**（`1024 / 1000 = 1.024`）。
2. **吞吐率气泡面积编码基于不可比计时口径与未修正的 I/O 异常均值**：
   - 原脚本 L407 使用 `halo_s = 120 + 0.0014 * ev_s` 将吞吐率编码为气泡面积，并在标签中展示 `VELOX 143.7k/s (w)`、`ORTHRUS 14.2k/s`。
   - 据任务一审计（`VELOX_TIMING_AUDIT_ZH.md`）：四个系统的推理计时边界两两均不完全一致，且 E5 上 VELOX Seed 1 发生 5.11× NTFS/fuseblk 磁盘落盘停顿导致 Formula A 均值（`111,732.81 ev/s`）较 Formula B/C 汇总吞吐率（`64,430.18 ev/s`）高估 +73.42%，ORTHRUS E5 亦存在 +22.31% Jensen 膨胀。继续使用吞吐率气泡面积会在视觉上误导读者。
3. **KAIROS 外部文献显存被错误绘制为本地 RTX 4090 OOM 定量散点**：
   - 原脚本 L344–L349、L485 在 THEIA_E3 与 THEIA_E5 两个子图的 `x = 29.0` 处均绘制了红色 `×` 散点并标注 `KAIROS† 29 GB (OOM)`，图注声称 `KAIROS† 29 GB peak GPU memory from PIDSMaker exceeds 24 GB RTX 4090 capacity (OOM).`。
   - 详见第 4 节 KAIROS 专项核查：KAIROS 从未在本地 RTX 4090 上运行，也从未产生本地 OOM 日志，原图中两个面板共用 `29 GB` 坐标缺乏同硬件与逐数据集实测依据。
4. **Pareto Frontier 图例未区分 Best-Seed 与 3-Seed Mean**：
   - 原图例仅写 `Memory–MCC Pareto Frontier`，未声明虚线连接的是 Best-Seed MCC；在 THEIA_E5 上，Best-Seed Pareto 前沿与 3-Seed Mean Pareto 前沿并不相同。
5. **位图分辨率不足**：原脚本以 300 dpi 导出 PNG，本次按投稿要求提升至 **600 dpi**。

---

## 2. 修复前后数值与单位逐项对照（严格二进制 `1 GiB = 1,024 MiB`）

所有数据均由 `generate_figure2_verified.py` 确定性读取自 `plan_a_alpha100_all_tables.json`、VELOX 原始 `*_timing.json`（补核 Reserved MiB）及 `host_rss_verified.csv`，并经程序断言与 Section 5.2/5.3 权威数值 100% 吻合（未混入旧版 `alpha = 1.05` MCC）：

| 数据集 | 方法 | 原始 Alloc (MiB) | 修复前横坐标 (`/1000`, 错标 GB) | **修复后横坐标 (`GiB = MiB/1024`)** | 原始 Resv (MiB) | 修复前 Resv (`/1000`) | **修复后 Resv (`GiB`)** | Best MCC (Seed) | 3-Seed Mean MCC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **THEIA_E3** | **MSTC-PIDS** | 866.55 | 0.8666 (0.87) | **0.8462 (0.85 GiB)** | 902.00 | 0.9020 (0.90) | **0.8809 (0.88 GiB)** | **0.3590** (S2) | **0.2301** |
| **THEIA_E3** | ORTHRUS | 2,674.39 | 2.6744 (2.67) | **2.6117 (2.61 GiB)** | 7,918.00 | 7.9180 (7.92) | **7.7324 (7.73 GiB)** | 0.1340 (S2) | 0.1281 |
| **THEIA_E3** | VELOX | 5,078.61 | 5.0786 (5.08) | **4.9596 (4.96 GiB)** | 5,120.00 | *(未显示)* | **5.0000 (5.00 GiB)** | 0.0679 (S2) | 0.0226 |
| **THEIA_E3** | ProvFusion | 4,128.19 | 4.1282 (4.13) | **4.0314 (4.03 GiB)** | 6,294.00 | 6.2940 (6.29) | **6.1465 (6.15 GiB)** | 0.7393 (S2) | 0.7070 |
| **THEIA_E5** | **MSTC-PIDS** | 1,166.60 | 1.1666 (1.17) | **1.1393 (1.14 GiB)** | 1,182.00 | 1.1820 (1.18) | **1.1543 (1.15 GiB)** | **0.2408** (S0) | **0.0802** |
| **THEIA_E5** | ORTHRUS | 4,033.33 | 4.0333 (4.03) | **3.9388 (3.94 GiB)** | 11,640.00 | 11.6400 (11.64) | **11.3672 (11.37 GiB)** | 0.0802 (S0) | 0.0267 |
| **THEIA_E5** | VELOX | 2,838.47 | 2.8385 (2.84) | **2.7719 (2.77 GiB)** | 2,892.00 | *(未显示)* | **2.8242 (2.82 GiB)** | 0.1702 (S1) | 0.1179 |
| **THEIA_E5** | ProvFusion | 13,051.82 | 13.0518 (13.05) | **12.7459 (12.75 GiB)** | 20,376.00 | 20.3760 (20.38) | **19.8984 (19.90 GiB)** | 0.3310 (S0) | 0.1103 |

- **RTX 4090 参考线**：统一为 **`24 GiB`**（`ax.axvline(24.0)`，与横坐标 `GiB` 严格一致）。
- **显存压缩倍率（严格同口径 `torch.cuda.max_memory_allocated`）**：单位换算前后倍率严格不变（`1024` 分子分母约去）：
  - THEIA_E5：MSTC-PIDS 相比 ProvFusion 降低 Alloc 显存 **`11.19×`（标注 `11.2×`）**、降低 Resv 显存 **`17.24×`**；相比 ORTHRUS 降低 Alloc **`3.46×`**、Resv **`9.85×`**；相比 VELOX 降低 Alloc **`2.43×`**、Resv **`2.45×`**。
  - THEIA_E3：MSTC-PIDS 相比 ProvFusion 降低 Alloc **`4.76×`**、Resv **`6.98×`**；相比 VELOX 降低 Alloc **`5.86×`**、Resv **`5.68×`**；相比 ORTHRUS 降低 Alloc **`3.09×`**、Resv **`8.78×`**。
- **THEIA_E5 宿主峰值 RSS 标注（全部统一二进制 `GiB` 并标明口径）**：
  - MSTC-PIDS：`10.02 GiB RSS*`（标准化独立评估子进程 `ru_maxrss`；图注补充生产 Seed 1/2 全生命周期均值 `9.95 GiB`）；
  - VELOX：`43.50 GiB†`（3 种子全生命周期 `/usr/bin/time -v` 均值；修复原图错标 `43.8 GB` 且单种子最大值混用问题）；
  - ProvFusion：`23.14 GiB† (S1–S2)`（2 种子全生命周期 `/usr/bin/time -v` 均值）。

---

## 3. Memory–MCC Pareto Frontier 独立核算

严格分离 Best-Seed MCC 与 3-Seed Mean MCC，**不混合两者构建同一前沿**（优化目标：最小化 `eval_alloc_gib`，最大化 `MCC`）：

| 数据集 | 统计口径 | Pareto Frontier 非支配方法序列 | 被支配方法及原因 |
|---|---|---|---|
| **THEIA_E3** | **Best-Seed MCC** *(图中虚线)* | `MSTC-PIDS (0.85 GiB, 0.3590)` → `ProvFusion (4.03 GiB, 0.7393)` | ORTHRUS (`2.61, 0.1340`) 与 VELOX (`4.96, 0.0679`) 均被 MSTC-PIDS 严格支配。 |
| **THEIA_E3** | **3-Seed Mean MCC** | `MSTC-PIDS (0.85 GiB, 0.2301)` → `ProvFusion (4.03 GiB, 0.7070)` | ORTHRUS (`2.61, 0.1281`) 与 VELOX (`4.96, 0.0226`) 均被 MSTC-PIDS 严格支配。 |
| **THEIA_E5** | **Best-Seed MCC** *(图中虚线)* | `MSTC-PIDS (1.14 GiB, 0.2408)` → `ProvFusion (12.75 GiB, 0.3310)` | VELOX (`2.77, 0.1702`) 与 ORTHRUS (`3.94, 0.0802`) 均被 MSTC-PIDS 严格支配。 |
| **THEIA_E5** | **3-Seed Mean MCC** *(图注特别声明)* | **`MSTC-PIDS (1.14 GiB, 0.0802)` → `VELOX (2.77 GiB, 0.1179)`** | ORTHRUS (`3.94, 0.0267`) 被 MSTC-PIDS 支配；**ProvFusion (`12.75, 0.1103`) 被 VELOX (`2.77, 0.1179`) 严格支配**！ |

- 图中虚线在图例与图注中明确标注为 **`Best-Seed Pareto Frontier`**，并在图注中如实写明 `E5 3-Seed Mean frontier: MSTC-PIDS → VELOX`，避免任何口径歧义。

---

## 4. KAIROS 外部 `29 GB` 显存记录专项追溯结果

针对原 Figure 2 引用的 `KAIROS† 29 GB (OOM)`，完成了本地仓库/归档、PIDSMaker 源码及外部发表文献的三层追溯：

1. **本地执行核查**：本地实验目录（`/mnt/datadisk/yby/baselines/`、`/mnt/datadisk/yby/mstc/`）中**不存在任何 KAIROS 训练/推理运行记录、日志或 RTX 4090 OOM 报错**。KAIROS **从未在本地 RTX 4090 上实际运行**。本地 `29 GB` 字符串仅硬编码出现在 `generate_plan_a_figures.py:L340,L346,L485` 及下游图审日志中。
2. **PIDSMaker 源码测量口径核查**：
   - 在 PIDSMaker 官方代码库 `/mnt/datadisk/yby/baselines/PIDSMaker/config/kairos.yml` 中，KAIROS 走统一 `orthrus` 流程（`encoder: graph_attention,tgn`），其测试显存统计位于 `src/detection/training_methods/orthrus_gnn_testing.py:L325`（HEAD）：
     `peak_inference_gpu_memory = torch.cuda.max_memory_allocated(device=device) / (1024 ** 3)`。
   - 代码层面虽除以 `1024**3`（二进制 GiB），但文献正文与图表统一写作 `GB`，且无法直接确认外部引用的 `29 GB` 是否取自同一 commit 与 `max_memory_allocated` 口径还是包含保留显存/宿主内存。
3. **外部文献硬件与数据集范围核查**：
   - PIDSMaker 原论文（Bilot et al., USENIX Security 2025, *"Sometimes Simpler is Better"*，及后续基准分析）运行于高端服务器（AMD EPYC + 1 TB RAM + **NVIDIA GA100 / A100 80 GB GPU**），而非消费级 RTX 4090。
   - 外部文献检索显示 `~29 GB` 对应 KAIROS 在大规模基准（如 `E5-THEIA`）上的高内存占用，**不能直接套用于 `THEIA_E3` 面板**，且其与本实验使用不同硬件、不同软件栈及 KDD'26 5-run Best MCC（E3 `0.00` / E5 `0.05`）跨体系混配。
4. **最终处置（严格执行 Section 5.5 红线）**：
   - **彻底移出定量散点比较**：从 Figure 2 两个面板移除 `KAIROS†` 红色 `×` 散点与 `(OOM)` 标注。
   - **不改写单位、不宣称本地 OOM、不虚构坐标**：不在图中将 `29 GB` 改写为 `29 GiB`，不将其描述为本地 RTX 4090 实测 OOM；仅在图注中保留客观定性排除声明（`external KAIROS literature footprint excluded (not locally measured)`）。若论文正文需要定性提及，应严格写作“外部 PIDSMaker 文献（A100 80 GB 平台）报告 KAIROS 在大型数据集上的峰值内存需求约 29 GB（原文单位 GB），未在本地 24 GiB RTX 4090 复现”。

---

## 5. 矢量导出与视觉质量验收（QA 清单）

| 验收维度 | 验收结果 | 实测证据 |
|---|---|---|
| 样式继承 | **PASS** | 完整保留原 Figure 2 Okabe-Ito 配色（朱红/灰蓝/海蓝/紫粉）、双面板 `(a) THEIA E3` / `(b) THEIA E5` 布局、`DejaVu Serif` 字体、标记形状（`o / s / ^ / D`）及实心 Best / 空心 Mean 编码。 |
| 取消吞吐率气泡编码 | **PASS** | 已彻底移除 `halo_s = 120 + 0.0014 * ev_s`；仅保留 MSTC-PIDS 固定视觉高亮环，不与任何吞吐率变量挂钩。 |
| 矢量文字可编辑性（PDF） | **PASS** | `pdffonts` 证实 `DejaVuSerif` 与 `DejaVuSerif-Bold` 均为 CID TrueType（`pdf.fonttype=42`，`emb=yes, sub=yes, uni=yes`），未转轮廓路径。 |
| 矢量文字可编辑性（SVG） | **PASS** | `svg.fonttype='none'`，XML 含 **63 个独立可编辑 `<text>` 节点**。 |
| 高分辨率位图（PNG） | **PASS** | 尺寸 `4500 × 2430 px`，元数据 DPI 精确为 **`600.0 × 600.0`**。 |
| 禁用词与单位扫描 | **PASS** | 渲染器与 SVG 全文扫描：`0` 处独立 `GB`、`0` 处 `OOM`、`0` 处 `Accuracy`、`0` 处 `/1000`。 |
| 自动排版碰撞与越界检查 | **PASS** | `text_items = 40`，`outside_canvas = []`（≥ 4 px 安全内边距），`collisions = []`（重叠阈值收严至 5% / 1 px）。 |
| 人工读图复核（`read_file` PNG） | **PASS** | 经两轮人工视觉检查与微调：修复首版底部图注右端裁切、E3 VELOX 压 `24 GiB` 虚线、E5 VELOX 压 Pareto 虚线及 E5 ORTHRUS 压 ProvFusion 空心菱形；终版两面板所有卡片、箭头、标记、虚线与参考线间距清晰，无任何重叠或裁切。 |
